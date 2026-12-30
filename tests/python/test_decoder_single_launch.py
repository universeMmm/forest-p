"""Validate launch policy propagation and clock accounting without accelerator access."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks import compare_decoder_launch as study

if __package__:
    from . import test_decoder_load_cli as decoder
else:
    import test_decoder_load_cli as decoder


AUTO = ("--mode", "cluster", "--device-policy", "auto")


class DecoderLaunchCliTests(unittest.TestCase):
    setUp = decoder.DecoderLoadCliTests.setUp
    invoke = decoder.DecoderLoadCliTests.invoke

    def test_spawn_switch_leaves_workload_budget_and_fixed_group_intact(self):
        for extra in ((), ("--fixed-ranks", "1")):
            flags = (*AUTO, "--probe-budget-seconds", "0", *extra)
            self.invoke(*flags)
            prior = self.cluster.AutoDevices.call_args.kwargs
            self.assertIs(prior["inline_single"], True)
            self.invoke(*flags, "--spawn-single")
            self.assertEqual(self.cluster.AutoDevices.call_args.kwargs, dict(prior, inline_single=False))
            self.assertEqual(prior["fixed_ranks"], (1,) if extra else None)
            self.assertEqual(prior["probe_budget_seconds"], 0.)

    def test_spawn_switch_requires_single_host_auto(self):
        for flags in ((), ("--mode", "hybrid"), ("--mode", "cluster"), (*AUTO, "--make-fixture"),
                      (*AUTO, "--num-nodes", "2", "--master-port", "12480", "--store-prefix", "pair")):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.invoke(*flags, "--spawn-single")
        self.cluster.launch.assert_not_called()


def example():
    cases = []
    for i, seed in enumerate(study.SEEDS):
        fixture = dict(train=str(i) * 64, valid="a" * 64, corpus=study.CORPUS_SHA,
                       initial_weights=str(i + 2) * 64)
        order = list(study.ARMS if not i else study.ARMS[::-1])
        runs = {}
        for arm in order:
            auto = arm in ("inline", "spawn")
            device = "cpu" if arm == "cpu" else "mps"
            cap = 8 if device == "cpu" else 16
            same = arm != "spawn"
            worker = dict(samples=1024, tokens=131072, device=device, microbatch_size=cap, cpu_threads=4)
            data = dict(seed=seed, mode="cluster" if auto else "native", devices=[device], workers=[worker],
                        samples=1024, tokens=131072, model="TinyDecoder", workload_config=study.CONFIG,
                        steps=64, batch=16, precision="float32", sequence_lengths=[128] * 64,
                        forest_p_operators_enabled_in_training=True, cpu_threads_by_rank=[4], microbatches=[cap],
                        history=[dict(step=n + 1, allocations=[16]) for n in range(64)],
                        optimizer=study.OPTIMIZER, training_seconds=3., source_sha256={"file": "c" * 64},
                        fixture_identity=fixture, final_weights_sha256="d" * 64,
                        validation=dict(device="cpu", loss=1., tokens=2048, cpu_threads=4),
                        worker_process=dict(same_process=same, script_start=101. if same else 105.,
                                            imports_end=103. if same else 107.),
                        phase_clock=dict(worker_start=109., training_start=110., training_end=113.,
                                         validation_start=115., validation_end=116., publication_start=117.))
            if auto:
                data["device_selection"] = dict(
                    roster=[dict(device="mps"), dict(device="cpu")], cache_written=False, source="budget",
                    selected_ranks=[0], calibration_seconds=.25,
                    plan=dict(completed_candidates=0, budget_seconds=0., skip_reason="seconds_budget_exceeded"))
            parent = dict(script_start=101., imports_end=103., launch_start=104., launcher_end=120.)
            runs[arm] = study._row(data, parent, 100., 22. + (i + 1) * study.ARMS.index(arm))
        cases.append(dict(seed=seed, order=order, fixture=fixture, fixture_s=2., runs=runs,
                          source_sha256=runs["cpu"]["source_sha256"], validation_gap=0.))
    return study._report(cases, "test-version")


class DecoderLaunchEvidenceTests(unittest.TestCase):
    def test_imports_and_selection_charged_once(self):
        report = study.check(example())
        self.assertEqual(report["preparation_s"], 4.)
        inline, child = [report["cases"][0]["runs"][k]["startup_s"] for k in ("inline", "spawn")]
        self.assertEqual((inline["dispatch"], child["dispatch"]), (4.75, 2.75))
        self.assertEqual((inline["worker_imports"], child["worker_imports"]), (0., 2.))
        self.assertEqual((inline["imports"], child["imports"]), (2., 2.))
        self.assertEqual(sum(child.values()), 25.)
        self.assertEqual(sum(inline.values()), 24.)
        self.assertAlmostEqual(report["summary"]["spawn"]["median_gap_pct"], 100 * 4.5 / 22)
        self.assertAlmostEqual(report["summary"]["spawn"]["worst_gap_pct"], 100 * 6 / 22)
        self.assertEqual(report["summary"]["spawn"]["total_s"], 53.)

    def test_timing_identity_process_and_budget_disagreement_rejected(self):
        report = example()
        for field, value in (("same_process", True), ("devices", ["cpu"]), ("tokens", 1024),
                             ("samples", 512), ("completed_candidates", 1), ("source", "cache"),
                             ("budget_s", 1.), ("input_sha256", "f" * 64), ("loss", 1.001),
                             ("worker_imports", 0.), ("worker_imports_end", 115.), ("selection_s", 1.5)):
            bad = deepcopy(report)
            row = bad["cases"][0]["runs"]["spawn"]
            where = row["clock_s"] if field == "worker_imports_end" else (
                row["startup_s"] if field == "worker_imports" else row)
            where[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.check(bad)

    def test_replay_stays_offline_and_recomputes_summary(self):
        report = example()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "receipts.json"
            path.write_text(json.dumps(report))
            raw = subprocess.check_output([sys.executable, "-B", "-S", study.__file__, "--check", path])
            self.assertEqual(json.loads(raw), report)
        report["summary"]["inline"]["total_s"] -= 1.
        with self.assertRaisesRegex(ValueError, "totals"):
            study.check(report)


if __name__ == "__main__":
    unittest.main()
