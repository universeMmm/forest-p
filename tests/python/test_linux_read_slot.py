"""Verify the independent Linux reader never owns the creator's name or write access."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import unittest

from forest_p import hybrid


@unittest.skipUnless(sys.platform.startswith("linux") and os.path.isdir("/dev/shm"), "requires Linux POSIX shm")
class LinuxReadSlotTests(unittest.TestCase):
    def test_independent_reader_exit_preserves_the_live_owner(self):
        with ExitStack() as resources:
            owner, descriptor = hybrid._open(size=64)
            resources.callback(owner.unlink)
            resources.callback(owner.close)
            owner.buf[32:36] = b"init"
            program = (
                "import sys\n"
                "from forest_p.hybrid import _LinuxReadSlot\n"
                "reader = _LinuxReadSlot(sys.argv[1])\n"
                "assert reader.buf[32:36] == b'init'\n"
                "reader.close()\n"
            )
            env = {**os.environ, "PYTHONPATH": str(Path(hybrid.__file__).resolve().parents[1])}
            subprocess.run([sys.executable, "-B", "-c", program, descriptor[0]], check=True, env=env, timeout=15)
            reader = hybrid._LinuxReadSlot(descriptor[0])
            resources.callback(reader.close)
            owner.buf[32:36] = b"next"
            self.assertEqual(reader.buf[32:36], b"next")
            with self.assertRaises(TypeError):
                reader.buf[32] = 0

    def test_reader_rejects_unrecognized_names(self):
        for name in (None, "", "psm_", "psm_1/2", "../psm_ab", "psm_" + "a" * 33):
            with self.subTest(name=name), self.assertRaises(OSError):
                hybrid._LinuxReadSlot(name)
