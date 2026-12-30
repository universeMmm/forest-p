"""Small, synthetic receipts for the offline Qwen comparison."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.compare_qwen_cluster import compare, main
from benchmarks.qwen_cluster import _digest


def _report(mode, devices, hosts, wall):
    physical = mode == "physical"
    contract = dict(mode=mode, devices=devices, model="qwen2", config_sha256=_digest("config"),
                    train_sha256=_digest("train"), validation_sha256=_digest("valid"),
                    frozen_sha256=_digest("base"), initial_adapter_sha256=_digest("adapter"),
                    steps=2, seed=737, lr=.0001, batch_size=2, max_length=8, lora_rank=8, alpha=16,
                    targets=["q_proj", "v_proj"], dtype="float32", trainable_parameters=128,
                    transformers="4.56", peft="0.17")
    width = 2 // len(devices)
    history = [dict(allocations=[width] * len(devices), loss=loss, valid_tokens=tokens)
               for loss, tokens in [(3.5, 5), (3.1, 7)]]
    workers = [dict(rank=i, node_rank=i, device=d, host_sha256=_digest(hosts[i]), torch="2.7",
                    microbatch_size=1, cpu_threads=2, trainer_init_seconds=.01,
                    starts=[i * width] * 2, samples=[width] * 2, trajectory_sha256=_digest(history),
                    frozen_sha256=contract["frozen_sha256"], adapter_sha256=_digest(devices),
                    gradient_upload_bytes=500 if i else None, weights_download_bytes=500 if i else None)
               for i, d in enumerate(devices)]
    return dict(contract=contract, history=history, workers=workers, optimizer_steps=2, valid_tokens=12,
                validation_tokens=3, validation_before=4., validation_loss=3., validation_before_seconds=.1,
                validation_seconds=.1, training_seconds=1., wall_seconds=wall, physical_hosts_checked=physical,
                transport="TCPStore" if physical else "FileStore", time_scope="Rank 0 wall time",
                byte_scope="Peer frames")


def _rehash(report):
    for worker in report["workers"]:
        worker["trajectory_sha256"] = _digest(report["history"])


class CompareQwenClusterTests(unittest.TestCase):
    def setUp(self):
        self.a = _report("single", ["mps"], ["a"], 5.)
        self.b = _report("single", ["cpu"], ["a"], 8.)
        self.pair = _report("local-pair", ["mps", "cpu"], ["a", "a"], 4.)

    def test_speed_comparison_excludes_recovery_and_export(self):
        for key in ("recovery", "adapter_export"):
            with self.assertRaisesRegex(ValueError, "excluded"):
                compare(self.a, self.b, dict(self.pair, **{key: {}}))
        self.a["workers"][0]["resumed_from_step"] = 1
        with self.assertRaisesRegex(ValueError, "original weights"):
            compare(self.a, self.b, self.pair)

    def test_quality_then_fastest_wall_including_setup(self):
        self.b["training_seconds"] = .2
        self.b["validation_before"] += .0001
        self.pair["history"][0]["loss"] += .0001
        _rehash(self.pair)
        result = compare(self.a, self.b, self.pair)
        self.assertFalse(result["physical_hosts_checked"])
        self.assertEqual(result["fastest_single"], "single_a")
        self.assertEqual(result["pair_minus_fastest_single_seconds"], -1.)
        self.assertEqual(result["pair_minus_fastest_single_percent"], -20.)
        self.assertAlmostEqual(result["max_abs_difference"]["trajectory"], .0001)
        self.assertEqual(result["time_scope"], self.pair["time_scope"])
        with self.assertRaisesRegex(ValueError, "tolerance"):
            compare(self.a, self.b, self.pair, tolerance=0)

    def test_physical_matches_hosts_and_builds_by_rank(self):
        b = _report("single", ["cuda:0"], ["b"], 2.)
        pair = _report("physical", ["mps", "cuda:0"], ["a", "b"], 3.)
        for worker in (b["workers"][0], pair["workers"][1]):
            worker.update(torch="2.7+cu", cpu_threads=4, microbatch_size=2)
        result = compare(self.a, b, pair)
        self.assertTrue(result["physical_hosts_checked"])
        self.assertEqual(result["fastest_single"], "single_b")
        self.assertEqual(result["pair_minus_fastest_single_percent"], 50.)
        with self.assertRaisesRegex(ValueError, "host_sha256"):
            compare(b, self.a, pair)
        pair["workers"][1]["host_sha256"] = _digest("a")
        with self.assertRaisesRegex(ValueError, "host count"):
            compare(self.a, b, pair)

    def test_any_pair_of_losses_must_meet_tolerance(self):
        for field in ("validation_before", "validation_loss", "trajectory"):
            a, b = deepcopy(self.a), deepcopy(self.b)
            for r, delta in ((a, .00015), (b, -.00015)):
                if field == "trajectory":
                    r["history"][0]["loss"] += delta
                    _rehash(r)
                else:
                    r[field] += delta
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "exceeds tolerance"):
                compare(a, b, self.pair)
            compare(a, b, self.pair, tolerance=.0004)

    def test_bad_or_missing_training_contract_fails_closed(self):
        for field, value in self.a["contract"].items():
            with self.subTest(missing=field), self.assertRaises(ValueError):
                a = deepcopy(self.a)
                del a["contract"][field]
                compare(a, self.b, self.pair)
            if field.endswith("_sha256") or field in ("seed", "lr", "max_length", "trainable_parameters"):
                a = deepcopy(self.a)
                a["contract"][field] = _digest("other") if field.endswith("_sha256") else value + 1
                with self.subTest(wrong=field), self.assertRaises(ValueError):
                    compare(a, self.b, self.pair)

    def test_receipts_and_exact_step_tokens_even_when_totals_match(self):
        self.pair["history"].reverse()
        with self.assertRaisesRegex(ValueError, "trajectory digest"):
            compare(self.a, self.b, self.pair)
        _rehash(self.pair)
        with self.assertRaisesRegex(ValueError, "valid_tokens mismatch"):
            compare(self.a, self.b, self.pair)
        self.pair["history"].reverse()
        _rehash(self.pair)
        for field, value in dict(adapter_sha256=_digest("wrong"), host_sha256=_digest("b"), starts=[2, 1],
                                 torch="2.8", microbatch_size=2, cpu_threads=3, samples=[True, 1],
                                 gradient_upload_bytes=-1, device="mps").items():
            pair = deepcopy(self.pair)
            pair["workers"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(self.a, self.b, pair)

    def test_bad_metrics_and_ambiguous_modes_fail(self):
        for field, value in dict(optimizer_steps=1, valid_tokens=13, validation_tokens=2, time_scope="other",
                                 validation_before=math.nan, validation_loss=math.inf, wall_seconds=0,
                                 training_seconds=math.nan, validation_seconds=False, history=[],
                                 workers=[{}], physical_hosts_checked=True, transport="TCPStore").items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(self.a, self.b, dict(self.pair, **{field: value}))
        for value in (math.inf, math.nan, -1, True):
            with self.assertRaises(ValueError):
                compare(self.a, self.b, self.pair, tolerance=value)
        for bad in (None, "2.0", math.nan, math.inf):
            self.pair["history"][0]["loss"] = bad
            with self.assertRaises(ValueError):
                compare(self.a, self.b, self.pair)

    def test_cli_requires_distinct_json_files_and_preserves_prior_output(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()), redirect_stdout(StringIO()) as stdout:
            paths = [Path(tmp) / name for name in ("a", "b", "pair")]
            for path, report in zip(paths, (self.a, self.b, self.pair)):
                path.write_text(json.dumps(report), encoding="utf-8")
            output = Path(tmp) / "summary.json"
            args = ["--single-a", str(paths[0]), "--single-b", str(paths[1]), "--pair", str(paths[2])]
            main([*args, "--output", str(output)])
            self.assertEqual(json.loads(stdout.getvalue()), json.loads(output.read_bytes()))
            for extra in (["--output", str(output)], ["--single-b", str(paths[0])], ["--tolerance", "nan"]):
                with self.assertRaises(SystemExit):
                    main([*args, *extra])
            for prefix in ('"wall_seconds": 1', '"extra": NaN', '"extra": 1e9999'):
                paths[2].write_text("{" + prefix + "," + json.dumps(self.pair)[1:], encoding="utf-8")
                with self.subTest(prefix=prefix), self.assertRaises(SystemExit):
                    main(args)
            self.assertEqual(json.loads(stdout.getvalue()), json.loads(output.read_bytes()))


if __name__ == "__main__":
    unittest.main()
