"""Offline two-Mac queue tests with a real history store and simulated workers."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import qwen_mac_queue as queue
from benchmarks import qwen_mac_worker as workers
from forest_p import _experiment_execution


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class MacQueueTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(output=self.root, first_seed=101)
        self.meta = dict(hosts=["local", "remote"])
        self.history = queue.ExperimentHistory(self.root / "prior", "qwen-lora-32x2", "test")
        self.elapsed = 0.
        # Advance the shared clock once, only after both workers have started.
        self.overlap = Barrier(2, action=lambda: self.tick(12.), timeout=2.)
        self.worker = self.mock(queue, "launch", side_effect=self.launch)
        self.connected = self.mock(queue, "connected", return_value=True)
        self.validate = self.mock(queue, "validate_run")
        self.compare = self.mock(queue, "compare_seed", return_value={})
        self.output = self.mock(queue, "print", create=True)
        self.mock(_experiment_execution, "perf_counter", side_effect=lambda: self.elapsed)

    def mock(self, module, name, **kwargs):
        hook = patch.object(module, name, **kwargs)
        self.addCleanup(hook.stop)
        return hook.start()

    def tick(self, seconds):
        self.elapsed += seconds
        return dict(quality_ok=True)

    def launch(self, args, folder, seed, label, hosts):
        if label == "preflight":
            return {}
        if folder.name in ("split", "auto"):
            self.overlap.wait()
        else:
            self.tick({"single_a": 10., "single_b": 11., "pair": 14.}[label])
        return dict(seed=seed, label=label)

    def test_study_replays_the_same_prior_for_every_held_out_pair(self):
        queue.study(self.args, self.meta, "test")
        schedule = json.loads((self.root / "schedule.json").read_text())
        self.assertEqual([r["first_seed"] for r in schedule], list(range(101, 113, 2)))
        self.assertEqual([r["prior"] for r in schedule], [True] * 2 + [False] * 4)
        self.assertEqual([r["order"].index("auto") for r in schedule[2:]], [0, 4, 0, 4])
        self.assertEqual(self.worker.call_count, 1 + 2 * (2 * 4 + 4 * 5))
        self.assertEqual(self.compare.call_count, 12)
        for seed, call in enumerate(self.compare.call_args_list, 101):
            rows, = call.args
            self.assertEqual(len(rows), 4 if seed < 105 else 5)
            self.assertEqual({receipt["seed"] for _, receipt in rows}, {seed})
            self.assertEqual({label for label, _ in rows}, {"single_a", "single_b", "pair"})

        prior = queue.forecast(self.history, True)["history"]
        self.assertEqual(len(prior["observations"]), 7)
        self.assertEqual({row["samples"] for row in prior["observations"]}, {2})
        for first in range(105, 113, 2):
            record = json.loads((self.root / str(first) / "auto" / "request.json").read_text())
            plan, report = record["plan"], record["execution"]
            self.assertEqual(plan["history"]["snapshot"], prior["snapshot"])
            self.assertEqual((record["chosen"], plan["selected"], report["selected"]),
                             ("split", "independent", "independent"))
            self.assertEqual(plan["plans"]["independent"]["makespan_seconds"], 12.)
            self.assertEqual(report["makespan_seconds"], 12.)
            self.assertEqual([row["resources"] for row in report["tasks"]], [["a"], ["b"]])

    def test_one_overlap_is_insufficient_and_a_missing_helper_forces_local(self):
        for seed in (101, 103):
            queue.request(self.args, self.meta, "test", "split", seed,
                          self.root / str(seed) / "split", self.history.directory)
            decision, _ = queue.decide(self.history, True, "auto")
            self.assertEqual(decision["chosen"], "local" if seed == 101 else "split")
        self.connected.return_value = False
        record = queue.request(self.args, self.meta, "test", "auto", 105,
                               self.root / "fallback", self.history.directory)
        self.assertEqual((record["peer"], record["chosen"]), (False, "local"))
        self.assertEqual([call.args[3] for call in self.worker.call_args_list[-2:]], ["single_a"] * 2)
        for mode in ("remote", "joint", "split"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "SSH master"):
                queue.decide(self.history, False, mode)

    def test_expired_or_changed_environment_never_reuses_remote(self):
        with patch("time.time", return_value=100.) as clock:
            self.history.run(queue.PLACEMENTS["remote"], lambda *_: self.tick(8.))
            self.assertEqual(queue.decide(self.history, True, "auto")[0]["chosen"], "remote")
            updated = queue.ExperimentHistory(self.history.directory, self.history.workload, "changed")
            self.assertEqual(queue.decide(updated, True, "auto")[0]["chosen"], "local")
            clock.return_value += self.history.max_age_seconds + 1.
            decision, plan = queue.decide(self.history, True, "auto")
            self.assertIsNone(plan["selected"])
            self.assertEqual((decision["chosen"], decision["reason"]), ("local", "no_eligible_history"))

    def test_different_devices_alone_do_not_authorize_concurrent_execution(self):
        self.history.run(queue.PLACEMENTS["local"], lambda task, *_: self.tick(5. if task == "first" else 11.))
        self.history.run(queue.PLACEMENTS["remote"], lambda task, *_: self.tick(11. if task == "first" else 5.))
        record = queue.request(self.args, self.meta, "test", "auto", 101,
                               self.root / "serial", self.history.directory)
        execution = record["execution"]
        self.assertEqual(record["chosen"], "serial_cross_host")
        self.assertEqual(execution["selected"], "independent")
        self.assertEqual(execution["history"]["batches"], 2)
        first, second = execution["tasks"]
        self.assertEqual((first["resources"], second["resources"]), (["a"], ["b"]))
        self.assertLessEqual(first["end_seconds"], second["start_seconds"])

    def test_failed_validation_persists_diagnostics_and_blocks_reuse(self):
        self.validate.side_effect = [None, ValueError("invalid receipt")]
        folder = self.root / "remote"
        with self.assertRaisesRegex(ValueError, "Execution failed"):
            queue.request(self.args, self.meta, "test", "remote", 101, folder, self.history.directory)
        report = json.loads((folder / "request.json").read_text())["execution"]
        self.assertEqual(report["failed_tasks"], ["second"])
        self.assertIn("invalid receipt", (folder / "second.error").read_text())
        self.assertEqual(queue.decide(self.history, True, "auto")[0]["chosen"], "local")

    def test_study_rejects_disjoint_jobs_that_did_not_overlap(self):
        schedule = [dict(first_seed=101, prior=True, order=["split"])]
        report = dict(history=dict(status="recorded", outcomes=[dict(accepted=False)]))
        with (
            patch.object(queue, "rounds", return_value=schedule),
            patch.object(queue, "request", return_value=dict(peer=True, chosen="split", execution=report)),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            queue.study(self.args, self.meta, "test")
        self.compare.assert_not_called()

    def test_plan_only_predicts_without_inspecting_or_launching_workers(self):
        argv = ["queue", "--plan-only", "--model-dir", ".", "--fixture", ".", "--worker-python", "worker",
                "--socket", "unused", "--ssh-config", "unused", "--host", "helper",
                "--history", str(self.history.directory)]
        with (
            patch.object(queue.sys, "argv", argv),
            patch.dict(queue.os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false"),
            patch.object(queue.os, "umask"),
            patch.object(queue, "endpoint"),
            patch.object(queue, "environment", return_value="test"),
            patch.object(queue, "inspect_workers") as inspect,
        ):
            self.history.run(queue.PLACEMENTS["joint"], lambda *_: self.tick(7.))
            queue.main()
        result = json.loads(self.output.call_args.args[0])
        self.assertEqual(result["chosen"], "joint")
        self.assertEqual(result["prediction"]["makespan_seconds"], 14.)
        inspect.assert_not_called()
        self.worker.assert_not_called()

    def test_existing_master_is_required_and_ssh_options_are_fixed(self):
        config = self.root / "ssh.conf"
        config.touch()
        args = SimpleNamespace(host="test-mac", port=29597, socket=self.root / "missing", ssh_config=config)
        workers.endpoint(args)
        self.assertTrue({"BatchMode=yes", "StrictHostKeyChecking=yes", "ProxyCommand=false",
                         "ForwardAgent=no"}.issubset(args.ssh))
        with patch.object(workers.subprocess, "run") as process:
            self.assertFalse(workers.connected(args))
            process.assert_not_called()
            with patch.object(Path, "is_socket", return_value=True):
                process.side_effect = workers.subprocess.TimeoutExpired("ssh", 3)
                self.assertFalse(workers.connected(args))
                self.assertEqual(process.call_args.args[0][-3:], ["-O", "check", "test-mac"])
        for args.host in ("-F", "a b", "a/b", ""):
            with self.assertRaisesRegex(ValueError, "SSH"):
                workers.endpoint(args)

    def test_auto_requires_actual_overlap_when_requesting_a_split(self):
        schedule = [dict(first_seed=101, prior=True, order=["auto"])]
        report = dict(history=dict(status="recorded", outcomes=[dict(accepted=False)]))
        with (
            patch.object(queue, "rounds", return_value=schedule),
            patch.object(queue, "request", return_value=dict(peer=True, chosen="split", execution=report)),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            queue.study(self.args, self.meta, "test")
        self.compare.assert_not_called()
