"""Synthetic dev53 reload evidence, requiring no GPU, model or torch."""
from copy import deepcopy
from hashlib import sha256
import unittest

from benchmarks import reload_qwen_root as audit


def _seal(report):
    report.pop("sha256", None)
    report["sha256"] = audit._digest(report)


def _trial(seed):
    trial, rows = dict(seed=seed, jobs={}), []
    recipe = dict(audit._RECIPE, seed=seed, devices=["mps", "mps"], mode="physical")
    original = {k: v for k, v in recipe.items() if k not in ("frozen_sha256", "trainable_parameters")}
    for phase in ("reference", "same", "shrink"):
        single = phase == "shrink"
        label = (seed, single)
        digest = audit._digest([label, "parameters"])
        export = dict(tensor_count=96, parameter_count=540672, bytes=2175168,
                      sha256=audit._digest([label, "weights"]), config_sha256=audit._digest(["config", single]))
        loss = 4.001 + (1.e-6 if single else 0.)
        metrics = dict(optimizer_steps=32, valid_tokens=2978)
        if single:
            check = dict(validation_before=8., validation_tokens=375, adapter_parameters=540672,
                         adapter_sha256=digest, frozen_sha256=recipe["frozen_sha256"], quality_ok=True,
                         executed_steps=16)
            report = dict(metrics, command="resume-root", trainer_version="0.5.0.dev53", seed=seed,
                          workload=sha256(audit._checkpoint_key(original).encode()).hexdigest(),
                          devices=["mps"], omit_frozen=True, steps=32, resumed_from_step=16,
                          recovery=dict(initial_ranks=2, executed_steps=16, batch_size=2,
                                        checkpoint_interval=8, retired_samples_by_rank=[16], samples_by_rank=[48]),
                          check=check, has_check=True, quality_ok=True, validation=loss,
                          export=dict(export, format="peft_qv"))
            _seal(report)
        else:
            cursor = 0 if phase == "reference" else 16
            report = dict(metrics, contract=dict(recipe, initial_adapter_sha256=audit._digest(seed)),
                          recovery=dict(resumed_from_step=cursor, executed_steps=32-cursor, interval=8,
                                        checkpoint_bytes=6825531, checkpoint_sha256="e"*64,
                                        omit_frozen=True, retired_samples_by_rank=[]),
                          workers=[dict(adapter_sha256=digest, frozen_sha256=recipe["frozen_sha256"])
                                   for _ in range(2)],
                          validation_before=8., validation_loss=loss, validation_tokens=375,
                          physical_hosts_checked=True, adapter_export=export)
        trial["jobs"][phase] = dict(report=report)
        measured = loss + 1.e-5
        rows.append(dict(phase=phase, seed=seed, adapter_sha256=digest, sha256=export["sha256"],
                         config_sha256=export["config_sha256"], validation_tokens=375,
                         reported_loss=loss, validation_loss=measured, gap=abs(measured-loss)))
    return trial, rows


class RootReloadTests(unittest.TestCase):
    def setUp(self):
        self.trials = []
        entries = []
        for seed in (96001, 96002, 96003):
            trial, rows = _trial(seed)
            self.trials.append(trial)
            entries.extend(rows)
        self.data = dict(kind="qwen-root-reload-v1", device="cpu", count=9, tolerance=2.e-4,
                         versions=audit.VERSIONS.copy(), frozen_sha256=audit._RECIPE["frozen_sha256"],
                         max_gap=max(r["gap"] for r in entries), deliveries=entries)
        self.shrink = self.trials[0]["jobs"]["shrink"]["report"]

    def test_both_devices_and_arbitrary_order(self):
        for device in ("cpu", "mps"):
            self.data["device"] = device
            self.data["deliveries"].reverse()
            self.assertEqual(audit.verify(self.data, self.trials[::-1]), self.data)

    def test_incomplete_or_repeated_deliveries(self):
        rows = self.data["deliveries"]
        for damaged in [rows[:-1], rows[:-1] + rows[:1], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                audit.verify(dict(self.data, deliveries=damaged, count=len(damaged)), self.trials)
        for trials in [self.trials[1:], self.trials[:2] + self.trials[:1]]:
            with self.assertRaises(ValueError):
                audit.verify(self.data, trials)

    def test_changed_environment_or_maximum(self):
        for field, value in (("device", "cuda:0"), ("max_gap", 0.), ("tolerance", .2),
                             ("versions", {}), ("frozen_sha256", "b"*64), ("path", "private")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.verify(dict(self.data, **{field: value}), self.trials)

    def test_public_row_bound_to_both_training_formats(self):
        for index in range(3):
            for key, value in (("seed", 96004), ("sha256", "c"*64), ("adapter_sha256", "a"*64),
                               ("config_sha256", "d"*64), ("reported_loss", 8.),
                               ("gap", 0.), ("validation_tokens", 374), ("validation_loss", float("nan"))):
                changed = deepcopy(self.data)
                changed["deliveries"][index][key] = value
                with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                    audit.verify(changed, self.trials)

    def test_recomputed_out_of_tolerance_loss(self):
        item = self.data["deliveries"][2]
        item["validation_loss"] += .01
        item["gap"] = self.data["max_gap"] = abs(item["validation_loss"]-item["reported_loss"])
        with self.assertRaisesRegex(ValueError, "tolerance"):
            audit.verify(self.data, self.trials)

    def test_cli_integrity_and_resealed_changes(self):
        self.shrink["sha256"] = "f"*64
        with self.assertRaises(ValueError):
            audit.verify(self.data, self.trials)
        for key, value in (("quality_ok", False), ("resumed_from_step", 8), ("workload", "e"*64),
                           ("check.frozen_sha256", "1"*64), ("recovery.samples_by_rank", [49]),
                           ("check.validation_tokens", 374), ("check.quality_ok", False)):
            trials = deepcopy(self.trials)
            report = trials[0]["jobs"]["shrink"]["report"]
            target = report
            *parents, field = key.split(".")
            for part in parents:
                target = target[part]
            target[field] = value
            _seal(report)
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(self.data, trials)

    def test_pair_must_agree(self):
        self.trials[-1]["jobs"]["same"]["report"]["workers"][1]["adapter_sha256"] = "3"*64
        with self.assertRaises(ValueError):
            audit.verify(self.data, self.trials)


if __name__ == "__main__":
    unittest.main()
