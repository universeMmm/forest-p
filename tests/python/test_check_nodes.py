"""Check a temporary node inventory without contacting SSH or real devices."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from benchmarks import check_nodes


class CheckNodesTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.node = self.root / "trainer"
        self.alias = "test-worker"
        self.hostname = "test-machine"
        self.private = "private-diagnostic-marker"
        mock = patch.object(subprocess, "run", side_effect=AssertionError("Unexpected SSH probe"))
        self.addCleanup(mock.stop)
        self.run_ssh = mock.start()

    def register(self, directory=None, **overrides):
        node = directory or self.node
        node.mkdir(exist_ok=True)
        config = dict(name=self.alias, hostname=self.hostname, ssh_config="ssh.conf")
        config.update(overrides)
        (node / "node.json").write_text(json.dumps(config))
        (node / "ssh.conf").write_text(f"Host {self.alias}\n    User {self.private}\n")

    def session(self):
        # Only the filesystem predicate is needed by the mocked SSH client.
        path = self.root / "training.sock"
        path.touch()
        self.register(control_socket=path.name)
        mock = patch.object(Path, "is_socket", autospec=True, side_effect=lambda p: p == path)
        self.addCleanup(mock.stop)
        mock.start()
        return path

    def reply(self, *replies):
        values = iter(replies)

        def run(command, **options):
            response = next(values)
            if isinstance(response, Exception):
                raise response
            code, stdout, stderr = response
            if not (options.get("text") or options.get("encoding") or options.get("universal_newlines")):
                stdout, stderr = stdout.encode(), stderr.encode()
            return subprocess.CompletedProcess(command, code, stdout, stderr)

        self.run_ssh.reset_mock()
        self.run_ssh.side_effect = run

    def check(self, root=None):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rows = check_nodes.check(root or self.root)
        for row in rows:
            self.assertEqual(set(row), {"node", "status", "via"})
            self.assertIn(row["via"], (None, "session", "batch"))
        for secret in (self.private, self.alias, self.hostname, str(self.root)):
            self.assertNotIn(secret, out.getvalue() + err.getvalue() + json.dumps(rows))
        return rows

    def assert_probe(self, index, path=None):
        call = self.run_ssh.call_args_list[index]
        command = list(map(str, call.args[0]))
        self.assertEqual(Path(command[0]).name, "ssh")
        self.assertFalse(call.kwargs.get("shell"))
        self.assertGreater(call.kwargs["timeout"], 0)
        self.assertTrue("-n" in command or call.kwargs.get("stdin") == subprocess.DEVNULL)
        self.assertEqual(command[-2:], [self.alias, "hostname"])
        self.assertEqual(Path(command[command.index("-F") + 1]), self.node / "ssh.conf")
        self.assertTrue(call.kwargs["capture_output"])
        self.assertEqual(call.kwargs["env"]["LC_ALL"], "C")
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "UpdateHostKeys=no",
                       "ControlMaster=no", "ClearAllForwardings=yes", "ForwardAgent=no",
                       "ForwardX11=no", "PermitLocalCommand=no"):
            self.assertIn(option, command)
        if path:
            self.assertEqual(Path(command[command.index("-S") + 1]), path)
            self.assertIn("ProxyCommand=false", command)
        else:
            self.assertNotIn("-S", command)
            self.assertIn("ControlPath=none", command)

    def test_missing_inventory_and_unregistered_group_directories(self):
        self.assertEqual(self.check(self.root / "missing"), [])
        (self.root / "group").mkdir()
        (self.root / "group" / "ssh.conf").touch()
        self.assertEqual(self.check(), [])
        self.run_ssh.assert_not_called()

    def test_batch_probe_checks_host_identity_and_reports_only_label(self):
        self.register()
        self.reply((0, self.hostname.upper() + ".\r\n", self.private))
        self.assertEqual(self.check(), [dict(node="trainer", status="ready", via="batch")])
        self.run_ssh.assert_called_once()
        self.assert_probe(0)

    def test_use_existing_session_without_extra_login(self):
        path = self.session()
        self.reply((0, self.hostname + "\n", self.private))
        self.assertEqual(self.check(), [dict(node="trainer", status="ready", via="session")])
        self.run_ssh.assert_called_once()
        self.assert_probe(0, path)

    def test_stale_session_falls_back_to_noninteractive_probe(self):
        path = self.session()
        self.reply((255, "", "Control socket connect failed: Connection refused"),
                   (0, self.hostname, self.private))
        self.assertEqual(self.check(), [dict(node="trainer", status="ready", via="batch")])
        self.assertEqual(self.run_ssh.call_count, 2)
        self.assert_probe(0, path)
        self.assert_probe(1)
        self.assertNotIn(str(path), list(map(str, self.run_ssh.call_args.args[0])))

    def test_missing_socket_goes_straight_to_batch(self):
        self.register(control_socket="missing.sock")
        self.reply((0, self.hostname, ""))
        self.assertEqual(self.check(), [dict(node="trainer", status="ready", via="batch")])
        self.run_ssh.assert_called_once()
        self.assert_probe(0)

    def test_wrong_machine_on_session_is_terminal(self):
        path = self.session()
        self.reply((0, self.private + "\n", ""))
        row, = self.check()
        self.assertEqual(row["status"], "identity_mismatch")
        self.run_ssh.assert_called_once()
        self.assert_probe(0, path)

    def test_host_key_failure_on_existing_session_is_terminal(self):
        path = self.session()
        self.reply((255, "", f"REMOTE HOST IDENTIFICATION HAS CHANGED! {self.private}"))
        self.assertEqual(self.check(), [dict(node="trainer", status="host_key_failed", via=None)])
        self.run_ssh.assert_called_once()
        self.assert_probe(0, path)

    def test_unexpected_batch_output_cannot_be_reported_as_ready(self):
        self.register()
        for response in ("", self.private, self.hostname + "\n" + self.private):
            with self.subTest(response=response):
                self.reply((0, response, ""))
                self.assertEqual(self.check(), [dict(node="trainer", status="identity_mismatch", via=None)])

    def test_failed_probes_have_specific_redacted_status(self):
        self.register()
        for message, status in (
                ("Permission denied (publickey,password).", "login_required"),
                ("Host key verification failed.", "host_key_failed"),
                ("Connection timed out", "timeout"),
                ("No route to host", "unreachable"),
                ("Connection refused", "unreachable"),
                ("unexpected transport error", "check_error")):
            with self.subTest(status=status, message=message):
                self.reply((255, self.private, f"{self.private}: {message}"))
                row, = self.check()
                self.assertEqual(row["status"], status)
                self.run_ssh.assert_called_once()

    def test_deadline_and_missing_client_do_not_leak_exceptions(self):
        self.register()
        for error, status in ((subprocess.TimeoutExpired(self.private, 5), "timeout"),
                              (FileNotFoundError(self.private), "check_error")):
            with self.subTest(status=status):
                self.reply(error)
                row, = self.check()
                self.assertEqual(row["status"], status)

    def test_bad_inventory_does_not_launch_ssh(self):
        for changes in (dict(name="-V"), dict(name="host with spaces"), dict(ssh_config="../ssh.conf"),
                        dict(hostname=None), dict(hostname=""), dict(hostname="test\nother"),
                        dict(control_socket="../foreign.sock"), dict(control_socket="/outside.sock"),
                        dict(control_socket="training.txt")):
            with self.subTest(changes=changes):
                self.register(**changes)
                row, = self.check()
                self.assertEqual(row, dict(node="trainer", status="invalid_config", via=None))
        self.register()
        (self.node / "ssh.conf").unlink()
        row, = self.check()
        self.assertEqual(row["status"], "invalid_config")
        self.run_ssh.assert_not_called()

    @skipUnless(os.name == "posix", "Unprivileged symlinks required")
    def test_configuration_and_registration_cannot_be_symlinks(self):
        self.register()
        for filename in ("node.json", "ssh.conf"):
            with self.subTest(filename=filename):
                path = self.node / filename
                target = path.rename(self.root / filename)
                path.symlink_to(target)
                self.assertEqual(self.check(), [dict(node="trainer", status="invalid_config", via=None)])
                path.unlink()
                target.rename(path)
        self.run_ssh.assert_not_called()

    def test_malformed_entry_does_not_hide_other_nodes(self):
        other = self.root / "another"
        self.register(other)
        (other / "node.json").write_text("{")
        self.register()
        self.reply((0, self.hostname, ""))
        self.assertCountEqual(self.check(), [dict(node="another", status="invalid_config", via=None),
                                             dict(node="trainer", status="ready", via="batch")])
        self.run_ssh.assert_called_once()

    def test_cli_strict_mode_requires_a_nonempty_fully_ready_inventory(self):
        ready = dict(node="trainer", status="ready", via="batch")
        missing = dict(node="other", status="login_required", via=None)
        for extra, rows, code in (([], [missing], 0), (["--require-all"], [], 1),
                                  (["--require-all"], [ready, missing], 1),
                                  (["--require-all"], [ready], 0)):
            with self.subTest(rows=rows), patch.object(check_nodes, "check", return_value=rows), \
                    patch("sys.argv", ["check_nodes.py", *extra]), redirect_stdout(StringIO()) as out:
                self.assertEqual(check_nodes.main(), code)
                self.assertEqual(json.loads(out.getvalue()),
                                 dict(registered=len(rows), ready=rows.count(ready), nodes=rows))
        self.run_ssh.assert_not_called()
