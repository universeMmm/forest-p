"""A failed, previously admitted helper may be absent at the next launch."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import elastic
from forest_p.training import Checkpoints, TrainingJob


def recipe(folder, ctx=None, *, phase="reference"):
    def model():
        m = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(m.weight)
        return m

    def batch(step, start, stop, device):
        if phase == "fault" and ctx.rank == 1 and step == 2:
            (folder / "helper-exited").touch()
            os._exit(79)  # Simulate losing a spawned helper before the third update.
        return torch.arange(start, stop, device=device, dtype=torch.float32) + step

    return TrainingJob(model, lambda m: torch.optim.SGD(m.parameters(), lr=.125, momentum=.5),
                       batch, lambda m, x: ((m.weight * x).sum(), len(x)),
                       scheduler_factory=lambda opt: torch.optim.lr_scheduler.StepLR(opt, 2, .5),
                       steps=5, normalization="tokens", batch_size=8, microbatch_size=2, dynamic=False)


def worker(ctx, folder, phase):
    torch.set_num_threads(1)
    job = recipe(folder, ctx, phase=phase)
    config = Checkpoints(folder, "fault", interval=2, resume=phase != "fault",
                         allow_shrink=phase in ("shrink", "wrong_host"))
    try:
        result = replace(job, checkpoints=config).run(ctx)
    except ValueError as exc:
        if phase in ("strict", "wrong_host") and "topology" in str(exc):
            (folder / phase).touch()
            return
        raise
    if phase not in ("shrink", "repeat"):
        raise AssertionError(f"Unexpected training success for {phase}")
    ref = job.run(device="cpu")
    for field in ("model", "optimizer", "scheduler"):
        torch.testing.assert_close(getattr(result, field).state_dict(), getattr(ref, field).state_dict(), atol=0, rtol=0)
    torch.save(result.report, folder / (phase + ".pt"))


class ShrinkTests(unittest.TestCase):
    def test_failed_helper_restart_and_repeat(self):
        with TemporaryDirectory() as td, patch("forest_p._cluster_membership.discover_local_devices",
                                                return_value=("cpu",)):
            folder = Path(td)
            store = torch.distributed.FileStore(str(folder / "store"), -1)

            def launch(node, phase):
                hostname = "other" if phase == "wrong_host" else f"host-{node}"
                return elastic.launch(worker, store=store, prefix=phase, node_rank=node, host=hostname,
                                      required=(0,), optional=(1,), timeout_seconds=30,
                                      optional_wait_seconds=4 if phase == "fault" else 0, args=(folder, phase))

            with ThreadPoolExecutor(2) as pool:
                hosts = [pool.submit(launch, node, "fault") for node in (0, 1)]
                for host in hosts:
                    with self.assertRaises(RuntimeError):
                        host.result()
            self.assertTrue((folder / "helper-exited").exists())
            self.assertEqual(len(list(Checkpoints(folder, "fault").folder.glob("*.pt"))), 1)
            for phase in ("strict", "wrong_host", "shrink", "repeat"):
                admission, membership = launch(0, phase)
                self.assertEqual((admission.nodes, membership.world_size), ((0,), 1))
            for name in ("strict", "wrong_host"):
                self.assertTrue((folder / name).exists())
            for phase, cursor in (("shrink", 2), ("repeat", 5)):
                result = torch.load(folder / (phase + ".pt"), weights_only=True)
                self.assertEqual(result["resumed_from_step"], cursor)
                self.assertEqual((result["optimizer_steps"], result["valid_tokens"]), (5, 40))
                self.assertEqual(result["samples_by_rank"], [32])
                self.assertEqual(result["retired_samples_by_rank"], [8])
                self.assertEqual([row["allocations"] for row in result["history"]], [[4, 4]] * 2 + [[8]] * 3)
