"""The installed offline doctor must diagnose only the device the user chose."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _cli_doctor as cli
from forest_p._optional import optional_torch


def fake_torch(*, store=True, cuda=None, count=0, mps=False):
    return SimpleNamespace(
        __version__="2.8.0+private",
        distributed=SimpleNamespace(is_available=lambda: store, FileStore=object),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        version=SimpleNamespace(cuda=cuda),
        cuda=SimpleNamespace(is_available=lambda: count > 0, device_count=lambda: count),
    )


class DoctorPreflightTests(unittest.TestCase):
    def rejected(self, result, stage, error):
        self.assertIs(result["passed"], False)
        self.assertEqual((result["stage"], result["error"]), (stage, error))
        self.assertTrue(result["hint"])
        self.assertNotIn("private", json.dumps(result, allow_nan=False))
        self.assertNotIn("training", result["checks"])

    def test_invalid_or_wrapped_device_index_never_starts_a_probe(self):
        with patch.object(cli, "optional_torch") as probe:
            for name in ("auto", "cpu:0", "mps:0", "cuda", "cuda:-1", "cuda:00", "cuda:128",
                         "cuda:256", "cuda:0\n", "cuda:２", "/private/secret", None):
                with self.subTest(name=name):
                    self.rejected(cli.doctor(name, train=True), "arguments", "invalid_arguments")
            self.rejected(cli.doctor(train=1), "arguments", "invalid_arguments")
            probe.assert_not_called()

    def test_torch_missing_does_not_emit_loader_paths(self):
        with patch.object(cli, "optional_torch", return_value=(None, "/private/secret")):
            r = cli.doctor(train=True)
        self.rejected(r, "torch", "torch_unavailable")
        self.assertIn("pip install", r["hint"])

    def test_unavailable_targets_never_fall_back_to_cpu(self):
        cases = [
            ("mps", fake_torch(), "mps_unavailable"),
            ("cuda:0", fake_torch(), "torch_no_cuda"),
            ("cuda:0", fake_torch(cuda="12"), "cuda_unavailable"),
            ("cuda:1", fake_torch(cuda="12", count=1), "cuda_index_out_of_range"),
        ]
        with patch.object(cli, "_exercise") as train:
            for device, runtime, error in cases:
                with self.subTest(device=device), patch.object(cli, "optional_torch", return_value=(runtime, None)):
                    self.rejected(cli.doctor(device, train=True), "device", error)
            train.assert_not_called()

    def test_store_required_for_local(self):
        with patch.object(cli, "optional_torch", return_value=(fake_torch(store=False), None)):
            self.rejected(cli.doctor(), "store", "store_unavailable")

    def test_diagnostics_by_default_never_train(self):
        runtime = fake_torch(cuda="12", count=2, mps=True)
        with patch.object(cli, "optional_torch", return_value=(runtime, None)), patch.object(cli, "_exercise") as train:
            for name in ("cpu", "mps", "cuda:0", "cuda:1"):
                r = cli.doctor(name)
                self.assertEqual((r["passed"], r["stage"], r["device"], r["train"]), (True, "complete", name, False))
                self.assertNotIn("training", r["checks"])
                self.assertNotIn("private", json.dumps(r, allow_nan=False))
            train.assert_not_called()


torch, _ = optional_torch()


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class DoctorTrainingTests(unittest.TestCase):
    def test_offline_cpu_and_visible_accelerators(self):
        names = ["cpu"]
        if torch.backends.mps.is_available():
            names.append("mps")
        if torch.version.cuda and torch.cuda.is_available():
            names.append("cuda:0")
        for name in names:
            with self.subTest(name=name), torch.inference_mode():
                py_rng, cpu_rng = random.getstate(), torch.get_rng_state()
                r = cli.doctor(name, train=True)
                self.assertTrue(r["passed"], r)
                self.assertEqual(r["device"], name)
                self.assertEqual(r["stage"], "complete")
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
                self.assertEqual(py_rng, random.getstate())
                training = r["checks"]["training"]
                self.assertEqual((training["resumed_from_step"], training["steps"]), (2, 4))
                for key in ("continuous_vs_cpu", "resumed_vs_cpu", "resumed_vs_continuous"):
                    summary = training[key]
                    self.assertIs(summary["quality_ok"], True)
                    self.assertEqual(summary["optimizer_steps"], 4)
                    for field in ("max_loss_difference", "validation_difference", "max_state_difference",
                                  "max_optimizer_difference"):
                        self.assertLessEqual(summary[field], training["atol"])
                json.dumps(r, allow_nan=False)

    def test_resume_failure_cleans_temporary_directory(self):
        with TemporaryDirectory() as tmp:
            real_run = cli._run

            def interrupt(*args, **kwargs):
                if kwargs.get("resume"):
                    raise OSError("/private/secret")
                return real_run(*args, **kwargs)

            with patch.object(cli, "_run", interrupt), patch.object(
                    cli, "TemporaryDirectory", side_effect=lambda **kw: TemporaryDirectory(dir=tmp, **kw)):
                r = cli.doctor(train=True)
            self.assertFalse(r["passed"])
            self.assertEqual(r["stage"], "resume")
            self.assertNotIn("private", json.dumps(r, allow_nan=False))
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_perturbed_momentum_fails_comparison(self):
        real_run = cli._run

        def corrupt(*args, **kwargs):
            r = real_run(*args, **kwargs)
            if kwargs.get("resume"):
                next(iter(r.optimizer.state.values()))["momentum_buffer"].add_(1.)
            return r

        with patch.object(cli, "_run", corrupt):
            r = cli.doctor(train=True)
        self.assertFalse(r["passed"])
        self.assertEqual(r["stage"], "compare")
        self.assertNotIn("training", r["checks"])
