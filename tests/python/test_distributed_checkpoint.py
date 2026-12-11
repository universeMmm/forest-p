"""Checkpoint compatibility for a DDP training job on a local Gloo group."""

from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from shutil import copyfile, copytree
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from torch import distributed as dist
    from torch import multiprocessing as mp

    from benchmarks.distributed_train import restore, save_checkpoint
    from forest_p.distributed import distributed_session


def _reject_invalid_rank_checkpoint(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    checkpoint = root / "saved"
    rank_file = checkpoint / "rank-1.pt"
    with distributed_session("cpu", rendezvous_file=root / "store") as session:
        model = torch.nn.Linear(2, 1, bias=False)
        wrapped = session.wrap(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)

        def update():
            optimizer.zero_grad(set_to_none=True)
            wrapped(torch.ones(1, 2)).sum().backward()
            optimizer.step()

        update()
        generator = torch.Generator().manual_seed(112 + rank)
        config = dict(engine="ddp", world_size=2, dtype="torch.float32")
        save_checkpoint(checkpoint, session, model, wrapped, optimizer, generator, config, 1)

        update()
        generator.manual_seed(321 + rank)
        torch.manual_seed(458 + rank)
        expected = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()),
                    generator.get_state(), torch.get_rng_state())
        if rank == 0:
            rank_file.unlink()
        dist.barrier()

        def check_failure(message):
            with unittest.TestCase().assertRaisesRegex(RuntimeError, message):
                restore(checkpoint, session, model, wrapped, optimizer, generator, config)
            current = model.state_dict(), optimizer.state_dict(), generator.get_state(), torch.get_rng_state()
            torch.testing.assert_close(current, expected, rtol=0, atol=0)

        check_failure(r"rank 1: .*rank-1\.pt")
        if rank == 0:
            manifest_path = checkpoint / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("rank_rng_sha256", None)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            torch.save(dict(generator=generator.get_state(), cpu_rng=torch.empty(0, dtype=torch.uint8)), rank_file)
        dist.barrier()
        check_failure(r"rank 1: .*cpu_rng")


def _reject_disagreeing_checkpoints(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    with distributed_session("cpu", rendezvous_file=root / "store") as session:
        model = torch.nn.Linear(2, 1, bias=False)
        wrapped = session.wrap(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        generator = torch.Generator().manual_seed(112 + rank)
        config = dict(engine="ddp", world_size=2, dtype="torch.float32")

        def update():
            optimizer.zero_grad(set_to_none=True)
            wrapped(torch.rand((1, 2), generator=generator)).sum().backward()
            optimizer.step()

        for step in (1, 2):
            update()
            save_checkpoint(root / f"step-{step}", session, model, wrapped, optimizer, generator, config, step)
        save_checkpoint(root / "another-step-2", session, model, wrapped, optimizer, generator, config, 2)
        saved = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()),
                 generator.get_state(), torch.get_rng_state())
        update()
        torch.manual_seed(458 + rank)
        current = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()),
                   generator.get_state(), torch.get_rng_state())

        def assert_state(expected):
            actual = model.state_dict(), optimizer.state_dict(), generator.get_state(), torch.get_rng_state()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        def check_failure(paths, expected):
            with unittest.TestCase().assertRaisesRegex(RuntimeError, expected):
                restore(root / paths[rank], session, model, wrapped, optimizer, generator, config)
            assert_state(current)

        check_failure(("step-1", "step-2"), r"Checkpoint manifests differ.*rank 0 step 1.*rank 1 step 2")
        check_failure(("step-2", "another-step-2"), r"Checkpoint manifests differ.*rank 0 step 2.*rank 1 step 2")
        if rank == 0:
            copytree(root / "step-2", root / "mixed-replica")
            copyfile(root / "step-1" / "training.pt", root / "mixed-replica" / "training.pt")
        dist.barrier()
        check_failure(("step-2", "mixed-replica"), r"rank 1: Checkpoint training payload does not match its manifest")
        if rank == 0:
            for name in ("step-1", "step-2", "mixed-replica"):
                path = root / name / "manifest.json"
                manifest = json.loads(path.read_text(encoding="utf-8"))
                del manifest["checkpoint_id"]
                del manifest["training_sha256"]
                del manifest["rank_rng_sha256"]
                path.write_text(json.dumps(manifest), encoding="utf-8")
        dist.barrier()
        check_failure(("step-1", "step-2"), r"rank 0 step 1 \(legacy\).*rank 1 step 2 \(legacy\)")
        check_failure(("step-2", "mixed-replica"), r"Checkpoint training payload differs across ranks")
        assert restore(root / "step-2", session, model, wrapped, optimizer, generator, config) == 2
        assert_state(saved)


def _reject_stale_sampler_checkpoint(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    checkpoint = root / "saved"
    rank_file = checkpoint / "rank-1.pt"
    stale_checkpoint = root / "stale"
    with distributed_session("cpu", rendezvous_file=root / "store") as session:
        model = torch.nn.Linear(2, 1, bias=False)
        wrapped = session.wrap(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        generator = torch.Generator().manual_seed(112)
        config = dict(engine="ddp", world_size=2, dtype="torch.float32")

        def update():
            optimizer.zero_grad(set_to_none=True)
            wrapped(torch.ones(1, 2)).sum().backward()
            optimizer.step()

        def snapshot():
            return (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()),
                    generator.get_state(), torch.get_rng_state())

        torch.manual_seed(1000 + rank)
        update()
        save_checkpoint(checkpoint, session, model, wrapped, optimizer, generator, config, 1)
        saved = snapshot()
        torch.manual_seed(2000 + rank)
        save_checkpoint(stale_checkpoint, session, model, wrapped, optimizer, generator, config, 1)
        update()
        generator.manual_seed(321 + rank)
        torch.manual_seed(458 + rank)
        current = snapshot()

        if rank == 0:
            original_bytes = rank_file.read_bytes()
            copyfile(stale_checkpoint / rank_file.name, rank_file)
        dist.barrier()
        with unittest.TestCase().assertRaisesRegex(
            RuntimeError, r"rank 1: Checkpoint rank RNG payload does not match its manifest",
        ):
            restore(checkpoint, session, model, wrapped, optimizer, generator, config, shared_sampler=True)
        torch.testing.assert_close(snapshot(), current, rtol=0, atol=0)

        if rank == 0:
            manifest_path = checkpoint / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["rank_rng_sha256"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            rank_file.write_bytes(original_bytes)
            original = torch.load(rank_file, map_location="cpu", weights_only=True)
            stale = torch.Generator().set_state(original["generator"])
            torch.randint(1000, (4,), generator=stale)
            torch.save(dict(original, generator=stale.get_state()), rank_file)
        dist.barrier()
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "Checkpoint shared sampler state differs"):
            restore(checkpoint, session, model, wrapped, optimizer, generator, config, shared_sampler=True)
        torch.testing.assert_close(snapshot(), current, rtol=0, atol=0)

        if rank == 0:
            torch.save(original, rank_file)
        dist.barrier()
        assert restore(checkpoint, session, model, wrapped, optimizer, generator, config, shared_sampler=True) == 1
        torch.testing.assert_close(snapshot(), saved, rtol=0, atol=0)


def _recover_failed_checkpoint_apply(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    checkpoint, peer_copy = root / "saved", root / "peer-copy"
    with distributed_session("cpu", rendezvous_file=root / "store") as session:
        model = torch.nn.Linear(2, 1)
        wrapped = session.wrap(model)
        parameters = tuple(model.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=.01)
        generator = torch.Generator().manual_seed(112)
        config = dict(engine="ddp", world_size=2, dtype="torch.float32")

        def update():
            optimizer.zero_grad(set_to_none=True)
            wrapped(torch.rand((1, 2), generator=generator)).sum().backward()
            optimizer.step()

        def snapshot():
            return (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()),
                    generator.get_state(), torch.get_rng_state())

        optimizer.param_groups[0]["fixture"] = {"tags": [1]}
        torch.manual_seed(1000 + rank)
        update()
        save_checkpoint(checkpoint, session, model, wrapped, optimizer, generator, config, 1)
        saved = snapshot()
        if rank == 0:
            copytree(checkpoint, peer_copy)
        update()
        optimizer.param_groups[0]["fixture"]["tags"].append(2)
        torch.manual_seed(458 + rank)
        live = snapshot()
        local_path = peer_copy if rank else checkpoint

        backup_failure = (patch.object(optimizer, "state_dict", side_effect=OSError("host memory unavailable"))
                          if rank else nullcontext())
        with backup_failure, unittest.TestCase().assertRaisesRegex(
            RuntimeError, "Could not snapshot live training state.*rank 1: host memory unavailable",
        ):
            restore(checkpoint, session, model, wrapped, optimizer, generator, config)
        torch.testing.assert_close(snapshot(), live, rtol=0, atol=0)

        for field, cause in (("optimizer", "parameter groups"), ("model", "size mismatch for bias")):
            target = optimizer if field == "optimizer" else model
            load = target.load_state_dict
            requested = False

            def fail_first_load(state):
                nonlocal requested
                if not requested:
                    requested = True
                    state = (dict(state, param_groups=[]) if field == "optimizer"
                             else dict(state, bias=torch.zeros(2)))
                return load(state)

            failure = patch.object(target, "load_state_dict", side_effect=fail_first_load) if rank else nullcontext()
            with failure, unittest.TestCase().assertRaisesRegex(
                RuntimeError, f"(?s)Checkpoint restore failed.*rank 1: .*{cause}",
            ):
                restore(local_path, session, model, wrapped, optimizer, generator, config, shared_sampler=True)
            torch.testing.assert_close(snapshot(), live, rtol=0, atol=0)
            assert all(p is original for p, original in zip(model.parameters(), parameters, strict=True))
            assert all(p is original for p, original in zip(optimizer.param_groups[0]["params"], parameters, strict=True))

        assert restore(local_path, session, model, wrapped, optimizer, generator, config, shared_sampler=True) == 1
        torch.testing.assert_close(snapshot(), saved, rtol=0, atol=0)


def _retry_after_checkpoint_serialization_failure(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    target = root / "retry"
    config = dict(engine="ddp", world_size=2, dtype="torch.float32")
    with distributed_session("cpu", rendezvous_file=root / "store") as session:
        model = torch.nn.Linear(2, 1)
        wrapped = session.wrap(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        generator = torch.Generator().manual_seed(112 + rank)
        wrapped(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        if rank == 0:
            optimizer.param_groups[0]["fixture"] = lambda: None
        with unittest.TestCase().assertRaisesRegex(RuntimeError, r"Can't (?:pickle|get) local object") as caught:
            save_checkpoint(target, session, model, wrapped, optimizer, generator, config, 1)
        errors = [None] * session.world_size
        dist.all_gather_object(errors, str(caught.exception))
        assert len(set(errors)) == 1
        assert not target.exists()
        assert not list(root.glob(".retry-*"))
        dist.barrier()

        optimizer.param_groups[0].pop("fixture", None)
        save_checkpoint(target, session, model, wrapped, optimizer, generator, config, 1)
        assert restore(target, session, model, wrapped, optimizer, generator, config) == 1


@unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "requires PyTorch Gloo")
class CheckpointTests(unittest.TestCase):
    def test_invalid_rank_state_fails_collectively_before_applying_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as work:
            mp.spawn(_reject_invalid_rank_checkpoint, args=(work,), nprocs=2, join=True)

    def test_disagreeing_checkpoints_fail_before_applying_any_rank_state(self):
        with tempfile.TemporaryDirectory() as work:
            mp.spawn(_reject_disagreeing_checkpoints, args=(work,), nprocs=2, join=True)

    def test_stale_shared_sampler_fails_before_applying_any_rank_state(self):
        with tempfile.TemporaryDirectory() as work:
            mp.spawn(_reject_stale_sampler_checkpoint, args=(work,), nprocs=2, join=True)

    def test_failed_checkpoint_apply_rolls_back_all_ranks(self):
        with tempfile.TemporaryDirectory() as work:
            mp.spawn(_recover_failed_checkpoint_apply, args=(work,), nprocs=2, join=True)

    def test_checkpoint_save_serialization_error_reaches_all_ranks_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as work:
            mp.spawn(_retry_after_checkpoint_serialization_failure, args=(work,), nprocs=2, join=True)

    def test_borrowed_group_respects_selected_cuda_device(self):
        # A caller can create its own group without torchrun's LOCAL_RANK variable.
        with patch.dict(os.environ), patch.multiple(torch.cuda, is_available=lambda: True, device_count=lambda: 3,
                                                    current_device=lambda: 2, set_device=lambda device: None), \
             patch.multiple(dist, is_initialized=lambda: True, get_backend=lambda: "nccl",
                            get_rank=lambda: 1, get_world_size=lambda: 3):
            os.environ.pop("LOCAL_RANK", None)
            for name, expected in (("cuda:1", 1), ("cuda", 2)):
                with distributed_session(name) as session:
                    self.assertEqual(session.device.index, expected)
            os.environ["LOCAL_RANK"] = "1"
            with patch("forest_p.distributed.select_device", return_value=torch.device("cuda:0")):
                with distributed_session() as session:
                    self.assertEqual(session.device, torch.device("cuda:1"))
            with self.assertRaisesRegex(ValueError, "differs from LOCAL_RANK"):
                with distributed_session("cuda:0"):
                    self.fail("Mismatched device accepted")

    def test_startup_cuda_error_does_not_silently_move_one_rank_to_cpu(self):
        status = {"device_errors": ["CUDA: LOCAL_RANK=2 is outside the visible CUDA devices"]}
        with patch.dict(os.environ, LOCAL_RANK="2"), patch.object(torch.version, "cuda", "12.8"), \
             patch("forest_p.distributed.select_device", return_value=torch.device("cpu")), \
             patch("forest_p.distributed.pytorch_status", return_value=status), \
             patch.multiple(dist, is_initialized=lambda: True, get_backend=lambda: "gloo",
                            get_rank=lambda: 2, get_world_size=lambda: 3):
            with self.assertRaisesRegex(RuntimeError, "LOCAL_RANK=2"):
                with distributed_session():
                    self.fail("Invalid automatic rank accepted")
            with distributed_session("cpu") as session:
                self.assertEqual(session.device, torch.device("cpu"))

    def test_round_trip_checks_configuration_and_preserves_previous_checkpoint(self):
        env = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}
        if sys.platform == "darwin":
            env["GLOO_SOCKET_IFNAME"] = "lo0"
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, env):
            root = Path(work)
            with distributed_session("cpu", rendezvous_file=root / "store") as session:
                model = torch.nn.Linear(3, 2)
                wrapped = session.wrap(model)
                opt = torch.optim.AdamW(model.parameters(), lr=0.01)
                generator = torch.Generator().manual_seed(112)
                wrapped(torch.ones(1, 3)).sum().backward()
                opt.step()
                config = dict(engine="ddp", world_size=1, dtype="torch.float32")
                save_checkpoint(root / "saved", session, model, wrapped, opt, generator, config, 1)
                weights = model.weight.detach().clone()
                rng = torch.rand(3, generator=generator)
                with torch.no_grad():
                    model.weight.zero_()
                with self.assertRaisesRegex(RuntimeError, "already exists"):
                    save_checkpoint(root / "saved", session, model, wrapped, opt, generator, config, 2)
                with patch("benchmarks.distributed_train.torch.save", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(RuntimeError, "disk full"):
                        save_checkpoint(root / "retry", session, model, wrapped, opt, generator, config, 2)
                self.assertFalse((root / "retry").exists())
                self.assertFalse(list(root.glob(".retry-*")))
                save_checkpoint(root / "retry", session, model, wrapped, opt, generator, config, 2)
                with self.assertRaises(ValueError):
                    restore(root / "saved", session, model, wrapped, opt, generator, dict(config, world_size=2))
                self.assertEqual(restore(root / "saved", session, model, wrapped, opt, generator, config), 1)
                torch.testing.assert_close(weights, model.weight)
                torch.testing.assert_close(rng, torch.rand(3, generator=generator))
