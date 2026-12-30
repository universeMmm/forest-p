"""Offline routing, receipt and held-out history checks for the two-Mac benchmark."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import measure_mac_routes as matrix
from benchmarks import run_mac_forecast as routes


def cached():
    groups = [[0], [1], [2], [3], [0, 1], [2, 3], [0, 2], [0, 1, 2, 3], [0, 3]]
    return dict(source="cache", selected=[3], completed=0, cached=False,
                forecasts=[dict(ranks=g) for g in groups])


class MacRoutesTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(seed=11, steps=12, mode="reuse", config=root/"cluster.json",
                                    ssh_config=root/"ssh.conf", socket=root/"socket", host="helper",
                                    history_dir=root/"times", environment="test", worker_python="worker",
                                    remote_python="remote", remote_dir="pair", base_python="base",
                                    output=root/"results", first_seed=10)
        self.args.config.write_text(json.dumps(dict(nodes=["main", "helper"], prefix="trial",
                                                   master_addr="127.0.0.1", master_port=30100)))
        self.args.ssh_config.write_text("Host helper\n")

    def test_cache_hit_is_not_a_cache_write(self):
        hit = cached()
        routes.check_selection("reuse", hit)
        probe = dict(hit, source="measured", completed=9, cached=True)
        routes.check_selection("probe", probe)
        forecasts = hit["forecasts"]
        for mode, bad in [
            ("reuse", probe), ("probe", hit), ("reuse", dict(hit, source="budget")),
            ("reuse", dict(hit, cached=True)), ("reuse", dict(hit, completed=1)),
            ("reuse", dict(hit, selected=[3, 3])), ("reuse", dict(hit, selected=[True])),
            ("probe", dict(probe, completed=8)), ("probe", dict(probe, cached=False)),
            ("probe", dict(probe, forecasts=forecasts[:-1] + forecasts[:1])),
        ]:
            with self.subTest(mode=mode, decision=bad), self.assertRaises(ValueError):
                routes.check_selection(mode, bad)

    def test_fixed_and_zero_budget_are_distinct(self):
        for mode, source, expected in (("zero", "budget", [0]), ("pair", "manual", [0, 2])):
            decision = dict(source=source, selected=expected, forecasts=[], completed=0, cached=False)
            routes.check_selection(mode, decision)
            with self.assertRaises(ValueError):
                routes.check_selection(mode, dict(decision, selected=[2]))

    def endpoints(self):
        revision = sha256(routes.SCRIPT.read_bytes() + routes.RECIPE.read_bytes()).hexdigest()
        result = dict(quality=dict(quality_ok=True, optimizer_steps=12),
                      workers=[dict(node=1, device="cpu")])
        return [(node, dict(node=node, mode="reuse", job="testjob", steps=12, seed=11,
                            revision=revision, selection=cached(), result=result if node else None,
                            trainer="test", torch="torch-test")) for node in (0, 1)]

    def run_mock(self, endpoints):
        with (patch.object(routes.secrets, "token_hex", return_value="testjob"),
              patch.object(Path, "is_socket", return_value=True),
              patch.object(routes, "version", return_value="test"),
              patch.object(routes.subprocess, "run") as ssh,
              patch.object(routes, "_run", return_value=endpoints) as worker):
            row = routes.run_once(self.args, "reuse", routes.load_cluster_config(self.args.config))
        self.assertEqual([c.args[0][-4] for c in ssh.call_args_list], ["forward", "cancel"])
        commands, port = worker.call_args.args
        self.assertEqual(port, 30100)
        self.assertEqual(commands[0][1][0], "worker")
        self.assertNotIn(str(self.args.history_dir), commands[1][1][-1])
        return row

    def test_remote_training_root_and_idle_coordinator(self):
        endpoints = self.endpoints()
        self.assertEqual(self.run_mock(endpoints)["result"], endpoints[1][1]["result"])
        for mode in ("duplicate", "misplaced", "missing"):
            endpoints = self.endpoints()
            if mode != "missing":
                endpoints[0][1]["result"] = endpoints[1][1]["result"]
            if mode != "duplicate":
                endpoints[1][1]["result"] = None
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "training root"):
                self.run_mock(endpoints)

    def test_mismatched_or_unqualified_receipt(self):
        for field, bad in (("revision", "stale"), ("job", "prior"), ("torch", "different"),
                           ("node", 0), ("seed", 99), ("selection", dict(cached(), selected=[1])),
                           ("workers", [dict(node=1, device="mps")]),
                           ("quality", dict(quality_ok=False, optimizer_steps=12)),
                           ("quality", dict(quality_ok=True, optimizer_steps=11))):
            endpoints = self.endpoints()
            row = endpoints[1][1]
            target = row["result"] if field in ("workers", "quality") else row
            target[field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_mock(endpoints)

    @unittest.skipUnless(find_spec("sqlite3"), "requires sqlite3")
    def test_missing_or_unrelated_history_does_not_submit(self):
        with (patch("socket.gethostname", return_value="main"),
              patch.object(routes, "run_once", return_value={"mode": "local-cpu"}) as submit):
            self.args.mode = "history"
            with self.assertRaisesRegex(ValueError, "no eligible timing history"):
                routes.measure(self.args)
            submit.assert_not_called()
            self.args.mode = "local-cpu"
            routes.measure(self.args)
            self.args.mode = "history"
            self.assertEqual(routes.measure(self.args)["mode"], "local-cpu")
            self.args.environment = "different-link"
            submit.reset_mock()
            with self.assertRaisesRegex(ValueError, "no eligible timing history"):
                routes.measure(self.args)
            submit.assert_not_called()

    def test_interleaving_and_seed_isolation(self):
        schedule = list(matrix.schedule(10))
        self.assertEqual(len(schedule), len(set(schedule)))
        self.assertEqual(len(schedule), 54)
        for variant in ("base", "full"):
            self.assertEqual([m for s, m, v in schedule if s == 10 and v == variant], list(matrix.FIXED))
            for seed in (11, 12):
                modes = [m for s, m, v in schedule if s == seed and v == variant]
                self.assertLess(modes.index("probe"), modes.index("reuse"))
                self.assertEqual(modes.index("history"), 0 if seed == 11 else len(modes)-1)
                previous = self.args.output/variant/"10"
                previous.mkdir(parents=True, exist_ok=True)
                (previous/"timing").write_text(variant)
                cmd = matrix.command(self.args, variant, seed, "history")
                folder = cmd[cmd.index("--history-dir")+1]
                self.assertEqual((folder/"timing").read_text(), variant)
                (folder/"timing").write_text("held out")
                self.assertEqual((previous/"timing").read_text(), variant)
        self.assertEqual({(s, m) for s, m, v in schedule if v == "direct"},
                         {(s, m) for s in (11, 12) for m in matrix.FIXED if m != "pair"})
