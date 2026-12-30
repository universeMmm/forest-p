"""Local experiment identity works with only the Python standard library."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from forest_p import _experiment_context as context


def _key():
    return context.context_key("model+data:v1", "mac-gpu:link-v1")


class ExperimentContextTests(unittest.TestCase):
    def test_only_a_stable_digest_of_distinct_fields_is_returned(self):
        value = _key()
        self.assertRegex(value, r"^[a-f0-9]{64}$")
        self.assertEqual(_key(), value)
        self.assertNotEqual(context.context_key("model+data:v2", "mac-gpu:link-v1"), value)
        self.assertNotEqual(context.context_key("model+data:v1", "mac-gpu:link-v2"), value)
        self.assertNotEqual(context.context_key("模型|输入", "主机"), context.context_key("模型", "输入|主机"))

    def test_validation_precedes_any_metadata_query(self):
        with patch.object(context.metadata, "version") as version:
            for invalid in ("", " \t\n", "\u3000", None, 1, False, b"job", []):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "workload"):
                    context.context_key(invalid, "ok")
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "environment"):
                    context.context_key("ok", invalid)
            version.assert_not_called()

    def test_host_os_cpu_and_interpreter_identity(self):
        base = _key()
        for target, field, value in ((context.socket, "gethostname", "new-host"),
                                     (context.platform, "system", "other-system"),
                                     (context.platform, "release", "other-release"),
                                     (context.platform, "version", "other-version"),
                                     (context.platform, "machine", "other-architecture"),
                                     (os, "cpu_count", 123456)):
            with self.subTest(field=field), patch.object(target, field, return_value=value):
                self.assertNotEqual(_key(), base)
        for field in ("executable", "prefix", "base_prefix", "version"):
            with self.subTest(field=field), patch.object(sys, field, getattr(sys, field) + "-other"):
                self.assertNotEqual(_key(), base)
        with patch.object(context, "__file__", "other-checkout/_experiment_context.py"):
            self.assertNotEqual(_key(), base)

    def test_bytecode_prefix_is_private_and_does_not_change_default_identity(self):
        with (patch.object(sys, "pycache_prefix", None),
              patch.object(context.json, "dumps", wraps=context.json.dumps) as encode):
            base = _key()
            self.assertNotIn("pycache_prefix", encode.call_args.args[0]["python"])
            # Changing the environment after startup does not alter Python's
            # active prefix. It may also have been ignored at startup.
            with patch.dict(os.environ, PYTHONPYCACHEPREFIX="unused"):
                self.assertEqual(_key(), base)
        with patch.object(sys, "pycache_prefix", ""):
            self.assertEqual(_key(), base)
        with patch.object(sys, "pycache_prefix", "private-bytecode-a"):
            first = _key()
            self.assertRegex(first, r"^[a-f0-9]{64}$")
            self.assertNotEqual(first, base)
            self.assertEqual(first, _key())
        with patch.object(sys, "pycache_prefix", os.path.abspath("private-bytecode-a")):
            self.assertEqual(_key(), first)
        with patch.object(sys, "pycache_prefix", "private-bytecode-b"):
            self.assertNotIn(_key(), (base, first))

    def test_affinity_is_order_independent_and_optional(self):
        with patch.object(os, "sched_getaffinity", create=True) as affinity:
            affinity.return_value = [7, 2]
            first = _key()
            affinity.return_value = [2, 7]
            self.assertEqual(_key(), first)
            affinity.return_value = [7]
            self.assertNotEqual(_key(), first)
            affinity.side_effect = PermissionError()
            self.assertNotEqual(_key(), first)

    def test_process_cpu_count_may_repeat_a_denied_affinity_query(self):
        def process_count():
            return len(os.sched_getaffinity(0))

        with (patch.object(os, "sched_getaffinity", create=True, side_effect=PermissionError()) as affinity,
              patch.object(os, "process_cpu_count", create=True, side_effect=process_count),
              patch.object(os, "cpu_count", return_value=8) as logical):
            restricted = _key()
            self.assertEqual(affinity.call_count, 2)
            self.assertEqual(_key(), restricted)
            logical.return_value = 4
            self.assertNotEqual(_key(), restricted)
            logical.return_value = 8
            affinity.side_effect = None
            affinity.return_value = {0, 1}
            self.assertNotEqual(_key(), restricted)

    def test_partial_system_probe_failures_keep_other_available_identity(self):
        with (patch.object(os, "sched_getaffinity", create=True, side_effect=NotImplementedError()),
              patch.object(os, "process_cpu_count", create=True, side_effect=PermissionError()),
              patch.object(os, "cpu_count", side_effect=OSError()),
              patch.object(context.platform, "machine", side_effect=OSError()),
              patch.object(context.socket, "gethostname", side_effect=PermissionError()),
              patch.object(context.platform, "node", return_value="host-a") as node):
            first = _key()
            self.assertRegex(first, r"^[a-f0-9]{64}$")
            node.return_value = "host-b"
            self.assertNotEqual(_key(), first)
            node.side_effect = OSError()
            self.assertNotEqual(_key(), first)

    def test_training_controls_change_key_and_unrelated_values_do_not(self):
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            base = _key()
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "PYTORCH_ENABLE_MPS_FALLBACK", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
                with self.subTest(name=name), patch.dict(os.environ, {name: "new-setting"}):
                    self.assertNotEqual(_key(), base)
            os.environ["UNRELATED_ENVIRONMENT_SECRET"] = "changed"
            self.assertEqual(_key(), base)
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            self.assertNotEqual(_key(), base)

    def test_versions_can_be_absent_or_change_independently(self):
        with patch.object(context.metadata, "version", side_effect=context.metadata.PackageNotFoundError):
            missing = _key()
        with patch.object(context.metadata, "version", side_effect=OSError):
            self.assertEqual(_key(), missing)
        versions = {name: "1.0" for name in ("forest-p", "torch", "transformers", "peft")}
        with patch.object(context.metadata, "version", side_effect=versions.__getitem__):
            first = _key()
            self.assertNotEqual(first, missing)
            for name in versions:
                with self.subTest(name=name), patch.dict(versions, {name: "2.0"}):
                    self.assertNotEqual(_key(), first)

    def test_standalone_source_no_training_import_network_or_writes(self):
        # Loading the module directly isolates it from package startup hooks.
        script = """
import importlib.util, os, sys
def guard(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'):
        raise AssertionError(event)
    if event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        raise AssertionError('file write')
    if event == 'import' and args[0].split('.')[0] in ('torch', 'peft', 'transformers'):
        raise AssertionError('training import')
sys.addaudithook(guard)
spec = importlib.util.spec_from_file_location('standalone_context', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.context_key('model', 'host'))
"""
        def run(*flags):
            cmd = [sys.executable, "-I", "-S", "-B", *flags, "-c", script, context.__file__]
            completed = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            return completed.stdout.strip()

        first = run()
        self.assertRegex(first, r"^[a-f0-9]{64}$")
        self.assertEqual(run(), first)
        self.assertNotEqual(run("-O"), first)


if __name__ == "__main__":
    unittest.main()
