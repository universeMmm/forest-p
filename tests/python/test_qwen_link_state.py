"""Offline checkpoint evidence replay. The real tensor audit is a separate CLI."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from benchmarks import qwen_link_state as audit


class StateTests(unittest.TestCase):
    def setUp(self):
        self.reports = {}
        contract = dict(seed=7, steps=32, batch_size=2, mode="physical", devices=["mps", "mps"])
        phases = {}
        for phase, cursor in audit.CURSORS.items():
            label = "reference" if phase == "same" else phase
            ranks = 1 if phase == "shrink" else 2
            history = [dict(allocations=[2] if ranks == 1 and i >= 16 else [1, 1],
                            loss=5. - i / 100, valid_tokens=110 + i % 2) for i in range(cursor)]
            row = dict(cursor=cursor, adamw_step=cursor, adamw_states=96, rng_ranks=ranks,
                       adapter_sha256=audit._digest([label, "adapter"]), base_sha256=audit._digest("base"),
                       checkpoint_sha256=audit._digest([phase, "file"]), checkpoint_bytes=5000,
                       **audit._history(history, phase))
            row.update({k + "_sha256": audit._digest([label, k]) for k in audit.EXACT})
            phases[phase] = row
            if phase != "fault":
                state = dict(checkpoint_bytes=5000, checkpoint_sha256=row["checkpoint_sha256"], omit_frozen=True)
                spec = dict(contract, mode="single", devices=["mps"]) if ranks == 1 else contract.copy()
                self.reports[phase] = dict(contract=spec, history=history, recovery=state,
                                           valid_tokens=row["valid_tokens"],
                                           workers=[dict(adapter_sha256=row["adapter_sha256"]) for _ in range(ranks)])
        self.reports["repeat"] = deepcopy(self.reports["shrink"])
        key = sha256(audit._checkpoint_key(contract).encode()).hexdigest()
        self.summary = dict(kind="qwen-link-state-v1", seed=7, scheduler=None, workload_sha256=key,
                            same_topology_exact=list(audit.EXACT), frozen_parameters_omitted=True, phases=phases)

    def check(self):
        return audit.verify_states(self.summary, self.reports)

    def test_matching_state_and_history(self):
        self.assertEqual(self.check(), self.summary)
        self.assertNotEqual(self.summary["phases"]["reference"]["optimizer_sha256"],
                            self.summary["phases"]["shrink"]["optimizer_sha256"])

    def test_wrong_counters_and_rng(self):
        for name in ("adamw_step", "adamw_states", "rng_ranks"):
            row = self.summary["phases"]["fault"]
            row[name] -= 1
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "optimizer or RNG"):
                self.check()
            row[name] += 1

    def test_same_topology_requires_every_component(self):
        for field in audit.EXACT:
            row = self.summary["phases"]["same"]
            name = field + "_sha256"
            original = row[name]
            row[name] = "f" * 64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.check()
            row[name] = original

    def test_prefix_and_frozen_base(self):
        for name in ("prefix_sha256", "base_sha256"):
            row = self.summary["phases"]["shrink"]
            original = row[name]
            row[name] = "a" * 64
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "prefix or frozen base"):
                self.check()
            row[name] = original

    def test_unobserved_scheduler(self):
        self.summary["scheduler"] = "none"
        with self.assertRaisesRegex(ValueError, "state audit"):
            self.check()

    def test_workload_must_match_all_reports(self):
        self.reports["shrink"]["contract"]["batch_size"] = 3
        with self.assertRaisesRegex(ValueError, "Workload"):
            self.check()

    def test_repeat_preserves_checkpoint(self):
        self.reports["repeat"]["recovery"]["checkpoint_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint receipt"):
            self.check()

    def test_bad_adapter_on_helper(self):
        self.reports["same"]["workers"][1]["adapter_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Adapter"):
            self.check()

    def test_wrong_allocation_or_token_history(self):
        self.reports["shrink"]["history"][16]["allocations"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "allocation"):
            self.check()
        self.reports["shrink"]["history"][16]["allocations"] = [2]
        self.reports["same"]["history"][1]["valid_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "history mismatch"):
            self.check()

    def test_step_must_match_every_adamw_slot(self):
        data = dict(schema=dict(optimizer=("torch.optim.adamw", "AdamW"), scheduler=("builtins", "NoneType")),
                    scheduler=None, cursor=16,
                    optimizer=dict(param_groups=[dict(params=[0], lr=1.e-4)],
                                   state={0: dict(step=SimpleNamespace(item=lambda: 15))}))
        with self.assertRaisesRegex(ValueError, "counter"):
            audit._optimizer(None, data, ["adapter"])

    def test_generation_endpoint_and_hash(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / ("forest-p-v1-" + "a" * 64)
            folder.mkdir()
            content = b"stand-in for a local checkpoint"
            digest = sha256(content).hexdigest()

            def write(step):
                path = folder / f"{step:020d}-{1:020d}-{digest}.pt"
                path.write_bytes(content)
                return path

            write(8)
            endpoint = write(16)
            self.assertEqual(audit._generation(root, 16), (endpoint, digest))
            endpoint.write_bytes(content[::-1])
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                audit._generation(root, 16)
            write(16)
            write(24)
            with self.assertRaisesRegex(ValueError, "Unexpected generation"):
                audit._generation(root, 16)


if __name__ == "__main__":
    unittest.main()
