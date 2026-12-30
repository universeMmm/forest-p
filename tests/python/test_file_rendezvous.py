"""Local FileStore and torchrun training lifecycle checks."""

from hashlib import sha256
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import setUpModule, torch

if torch is not None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    from benchmarks.compare_distributed import launcher_command
    from benchmarks.distributed_train import BATCH, LENGTH, prepare_engine, run, validation
    from forest_p.distributed import distributed_session


def _rank_train(rank, store_file, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    os.environ.pop("MASTER_ADDR", None)
    os.environ.pop("MASTER_PORT", None)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    with distributed_session("cpu", rendezvous_file=store_file) as session:
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        wrapped = session.wrap(model)
        opt = torch.optim.SGD(wrapped.parameters(), lr=0.1)
        wrapped(torch.tensor([[float(rank + 1)]])).sum().backward()
        opt.step()
        Path(work, f"rank-{rank}").write_text(str(model.weight.item()))


def _hold_local_worker(rank, world_size, store, args):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size))
    torch.set_num_threads(1)
    root = Path(args[0])
    with distributed_session("cpu", rendezvous_file=store):
        (root / f"ready-{rank}").write_text(str(os.getpid()))
        deadline = time.monotonic() + 20
        while not (root / "release").exists() and time.monotonic() < deadline:
            time.sleep(.02)
    (root / f"left-{rank}").touch()


def _reject_bad_rank_corpus(rank, work, corpus_digest):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    with distributed_session("cpu", rendezvous_file=root / "store") as session:
        with patch("benchmarks.train.CORPUS_SHA", corpus_digest), \
             patch.object(type(session), "wrap", side_effect=AssertionError("Invalid corpus reached DDP setup")):
            test = unittest.TestCase()
            for name, error, cause in (
                ("missing.txt", RuntimeError, "missing\\.txt"),
                ("corrupt.txt", ValueError, "Tiny Shakespeare SHA-256 mismatch"),
            ):
                args = SimpleNamespace(data=root / (name if rank else "healthy.txt"), global_batch=2,
                                       forest="off", precision="fp32", seed=101, engine="ddp")
                with test.assertRaisesRegex(error, f"Training startup failed: rank 1: .*{cause}"):
                    run(args, session, 0.0)


def _reject_disagreeing_options(rank, work, corpus_digest):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    options = dict(data=root / f"rank-{rank}.txt", global_batch=2, forest="off", precision="fp32", seed=101,
                   engine="ddp", steps=1, warmup=0, probe=False, resume=None, save=None, output=None)
    with distributed_session("cpu", rendezvous_file=root / "store") as session, \
         patch("benchmarks.train.CORPUS_SHA", corpus_digest), \
         patch("benchmarks.distributed_train.TinyDecoder", side_effect=AssertionError("Model setup reached")):
        test = unittest.TestCase()
        for name, value in (("global_batch", 4), ("seed", 102), ("precision", "auto"), ("steps", 2),
                            ("probe", True), ("resume", root / "checkpoint"), ("save", root / "save"),
                            ("output", root / "report.json")):
            local = options.copy()
            if rank:
                local[name] = value
            flag = name.replace("_", "-")
            with test.assertRaisesRegex(ValueError, rf"Workers disagree.*--{flag} \(rank 0=.*rank 1="):
                run(SimpleNamespace(**local), session, 0.0)

        # Identical content under different rank-local paths remains valid.
        with test.assertRaisesRegex(RuntimeError, "Training setup failed: rank 0: Model setup reached, rank 1: Model setup reached"):
            run(SimpleNamespace(**options), session, 0.0)


def _reject_failed_model_setup(rank, work, corpus_digest):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    root = Path(work)
    args = SimpleNamespace(data=root / "corpus.txt", global_batch=2, forest="off", precision="fp32", seed=101,
                           engine="ddp", steps=1, warmup=0, probe=False, resume=None, save=None, output=None)
    adamw = torch.optim.AdamW
    test = unittest.TestCase()
    with distributed_session("cpu", rendezvous_file=root / "store") as session, \
         patch("benchmarks.train.CORPUS_SHA", corpus_digest), \
         patch.object(type(session), "wrap", side_effect=AssertionError("Failed setup reached DDP")) as wrap:
        for stage in ("model", "optimizer"):
            def model(*args, **kwargs):
                if rank == 1 and stage == "model":
                    raise torch.OutOfMemoryError("injected model allocation failure")
                return torch.nn.Linear(1, 1)

            def optimizer(*args, **kwargs):
                if rank == 1 and stage == "optimizer":
                    raise torch.OutOfMemoryError("injected optimizer allocation failure")
                return adamw(*args, **kwargs)

            with patch("benchmarks.distributed_train.TinyDecoder", side_effect=model), \
                 patch.object(torch.optim, "AdamW", side_effect=optimizer):
                with test.assertRaisesRegex(RuntimeError, f"Training setup failed: rank 1: injected {stage} allocation failure"):
                    run(args, session, 0.0)
            wrap.assert_not_called()
            total = torch.tensor(rank + 1)
            dist.all_reduce(total)
            test.assertEqual(total.item(), 3)


def _reject_failed_validation(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    corpus = SimpleNamespace(valid=torch.zeros(2 * BATCH * LENGTH + 2, dtype=torch.long))

    class Model(torch.nn.Module):
        failure = None

        def forward(self, tokens):
            if rank == 1:
                if self.failure == "allocation":
                    raise torch.OutOfMemoryError("injected validation allocation failure")
                if self.failure == "nonfinite":
                    return torch.full((*tokens.shape, 4), float("nan"), device=tokens.device)
            return torch.zeros((*tokens.shape, 4), device=tokens.device)

    model = Model()
    test = unittest.TestCase()
    with distributed_session("cpu", rendezvous_file=Path(work) / "store") as session:
        model.failure = "allocation"
        with test.assertRaisesRegex(RuntimeError, "Validation failed: rank 1: injected validation allocation failure"):
            validation(model, session, corpus, torch.float32)
        model.failure = "nonfinite"
        with test.assertRaisesRegex(RuntimeError, "Non-finite validation loss"):
            validation(model, session, corpus, torch.float32)
        model.failure = None
        test.assertAlmostEqual(validation(model, session, corpus, torch.float32), math.log(4), places=6)


def _reject_bad_deepspeed_install(rank, work):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    test = unittest.TestCase()
    args = SimpleNamespace(engine="zero2", global_batch=2)
    engine = object()
    initialize = Mock(return_value=(engine, None, None, None))
    installed = SimpleNamespace(initialize=initialize)
    with distributed_session("cpu", rendezvous_file=Path(work) / "store") as session:
        # Use Gloo for the actual collectives and substitute the CUDA-only engine.
        zero2 = SimpleNamespace(rank=session.rank, world_size=session.world_size,
                                device=torch.device("cuda"), backend="nccl")
        for broken, detail in ((None, "Install DeepSpeed in this CUDA environment for ZeRO-2."),
                               (SimpleNamespace(), "DeepSpeed does not provide a callable initialize().")):
            failure = None
            with patch.dict(sys.modules, deepspeed=broken if rank else installed):
                try:
                    prepare_engine(args, zero2, None, None, torch.float32)
                except RuntimeError as exc:
                    failure = str(exc)
            observed = [None] * session.world_size
            dist.all_gather_object(observed, (failure, initialize.call_count))
            expected = f"DeepSpeed setup failed: rank 1: {detail}"
            test.assertEqual(observed, [(expected, 0), (expected, 0)])

        with patch.dict(sys.modules, deepspeed=installed):
            test.assertIs(prepare_engine(args, zero2, None, None, torch.float32), engine)
        initialize.assert_called_once()


class LocalRendezvousTests(unittest.TestCase):
    def test_windows_uses_filestore_by_default(self):
        for host in ("win32", "linux", "darwin"):
            automatic = launcher_command(2, "auto", host)
            self.assertEqual("benchmarks._spawn_local" in automatic, host == "win32")
            self.assertIn("benchmarks._spawn_local", launcher_command(2, "file", host))
            self.assertIn("torch.distributed.run", launcher_command(2, "torchrun", host))

    @unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "CPU Gloo backend required")
    def test_two_spawned_workers_average_gradients(self):
        with tempfile.TemporaryDirectory(prefix="forest p store ") as work:
            store_file = str(Path(work) / "共享 文件")
            mp.spawn(_rank_train, args=(store_file, work), nprocs=2, join=True)
            for rank in (0, 1):
                # Mean gradient of inputs 1 and 2 is 1.5 on both ranks.
                self.assertAlmostEqual(float(Path(work, f"rank-{rank}").read_text()), 0.85, places=6)

    def _assert_interrupt_stops_workers(self, command, root, stop_signal=signal.SIGINT):
        env = os.environ.copy()
        test_dir = Path(__file__).resolve().parent
        paths_for_imports = (str(test_dir), str(test_dir.parents[1]), env.get("PYTHONPATH", ""))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, paths_for_imports))
        paths = [root / f"ready-{rank}" for rank in (0, 1)]
        workers = []
        with (root / "launcher.log").open("w") as log, subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT,
        ) as launcher:
            try:
                deadline = time.monotonic() + 12
                while not all(path.exists() and path.stat().st_size for path in paths):
                    if launcher.poll() is not None or time.monotonic() >= deadline:
                        details = "\n".join(f"{path.name}\n{path.read_text()}" for path in sorted(root.glob("*.log")))
                        self.fail(f"Benchmark workers did not start\n{details}")
                    time.sleep(.02)
                workers = [int(path.read_text()) for path in paths]
                launcher.send_signal(stop_signal)
                exit_status = launcher.wait(timeout=5)
                if stop_signal == signal.SIGTERM:
                    self.assertEqual(exit_status, -signal.SIGTERM)
                else:
                    self.assertNotEqual(exit_status, 0)
                for pid in workers:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
            finally:
                (root / "release").touch()
                if launcher.poll() is None:
                    # On a startup timeout, let the comparison supervisor
                    # reap torchrun's separate process group before exiting.
                    # Its own escalation deadline is 35 seconds.
                    launcher.send_signal(signal.SIGINT)
                    try:
                        launcher.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        launcher.kill()
                        launcher.wait()
                deadline = time.monotonic() + 5
                for rank, pid in enumerate(workers):
                    while not (root / f"left-{rank}").exists() and time.monotonic() < deadline:
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            break
                        time.sleep(.02)

    @unittest.skipUnless(os.name == "posix" and torch is not None and dist.is_available() and dist.is_gloo_available(),
                         "POSIX signals and CPU Gloo backend required")
    def test_interrupting_file_launcher_stops_all_live_workers(self):
        code = ("from benchmarks import _spawn_local\n"
                "from test_file_rendezvous import _hold_local_worker\n"
                "_spawn_local.worker = _hold_local_worker\n_spawn_local.main()\n")
        for stop_signal in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(stop_signal=stop_signal), tempfile.TemporaryDirectory(prefix="forest-p-cancel-") as work:
                self._assert_interrupt_stops_workers(
                    [sys.executable, "-c", code, "--nproc", "2", work], Path(work), stop_signal,
                )

    @unittest.skipUnless(os.name == "posix" and torch is not None and dist.is_available() and dist.is_gloo_available(),
                         "POSIX SIGINT and CPU Gloo backend required")
    def test_interrupting_comparison_reaps_torchrun_workers(self):
        code = """\
from pathlib import Path
import sys
from types import SimpleNamespace
from benchmarks import compare_distributed as compare

root = Path(sys.argv[1])
worker = root / "worker.py"
original = compare.launcher_command

def fixture_command(nproc, launcher, host):
    # The elastic agent resolves the machine name for event metadata,
    # even with --local-addr. Isolate this DNS lookup in the supervisor
    # only. Run the real torchrun module and both unmodified processes.
    cmd = original(nproc, launcher, host)
    assert cmd[1:3] == ["-m", "torch.distributed.run"]
    bootstrap = ("import runpy, socket, sys; "
                 "socket.getfqdn = lambda name='': 'localhost'; "
                 "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
    return [cmd[0], "-c", bootstrap, *cmd[2:-2], str(worker), str(root)]

compare.launcher_command = fixture_command
args = SimpleNamespace(output=root, launcher="torchrun", device="cpu", data=worker,
                       steps=1, global_batch=2, precision="fp32")
compare.run_arm(compare.Arm(2, "ddp", "off"), 101, args)
"""
        for stop_signal in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(stop_signal=stop_signal), tempfile.TemporaryDirectory(
                prefix="forest-p-compare-cancel-",
            ) as work:
                root = Path(work)
                (root / "worker.py").write_text("import os, sys\nfrom test_file_rendezvous import _hold_local_worker\n"
                                                "_hold_local_worker(int(os.environ['RANK']), int(os.environ['WORLD_SIZE']),"
                                                " None, [sys.argv[1]])\n")
                self._assert_interrupt_stops_workers([sys.executable, "-c", code, work], root, stop_signal)

    @unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "CPU Gloo backend required")
    def test_missing_or_corrupted_corpus_aborts_all_ranks_before_model_setup(self):
        valid = b"To be, or not to be, that is the question.\n" * 16
        with tempfile.TemporaryDirectory(prefix="forest-p-local-corpus-") as work:
            root = Path(work)
            (root / "healthy.txt").write_bytes(valid)
            (root / "corrupt.txt").write_bytes(valid + b"?")
            mp.spawn(_reject_bad_rank_corpus, args=(work, sha256(valid).hexdigest()), nprocs=2, join=True)

    @unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "CPU Gloo backend required")
    def test_disagreeing_training_options_fail_before_model_setup(self):
        valid = b"To be, or not to be, that is the question.\n" * 16
        with tempfile.TemporaryDirectory(prefix="forest-p-rank-options-") as work:
            root = Path(work)
            for rank in (0, 1):
                (root / f"rank-{rank}.txt").write_bytes(valid)
            mp.spawn(_reject_disagreeing_options, args=(work, sha256(valid).hexdigest()), nprocs=2, join=True)

    @unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "CPU Gloo backend required")
    def test_failed_local_model_setup_aborts_all_ranks_before_ddp(self):
        valid = b"To be, or not to be, that is the question.\n" * 16
        with tempfile.TemporaryDirectory(prefix="forest-p-model-setup-") as work:
            (Path(work) / "corpus.txt").write_bytes(valid)
            mp.spawn(_reject_failed_model_setup, args=(work, sha256(valid).hexdigest()), nprocs=2, join=True)

    @unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "CPU Gloo backend required")
    def test_validation_failure_reaches_all_ranks_and_group_can_retry(self):
        with tempfile.TemporaryDirectory(prefix="forest-p-valid-failure-") as work:
            mp.spawn(_reject_failed_validation, args=(work,), nprocs=2, join=True)

    @unittest.skipUnless(torch is not None and dist.is_available() and dist.is_gloo_available(), "CPU Gloo backend required")
    def test_bad_deepspeed_install_aborts_all_ranks_before_engine_initialization(self):
        with tempfile.TemporaryDirectory(prefix="forest-p-deepspeed-setup-") as work:
            mp.spawn(_reject_bad_deepspeed_install, args=(work,), nprocs=2, join=True)
