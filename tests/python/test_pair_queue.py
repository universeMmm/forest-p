"""The queue must recover at pair boundaries without admitting abandoned work."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples import pair_queue as queue
from forest_p._optional import optional_torch


torch, _ = optional_torch()
RECIPE = Path(__file__).resolve().parents[2] / "examples" / "forecast.py"


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires PyTorch FileStore")
class PairQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.script = self.home / "work file.py"
        shutil.copyfile(RECIPE, self.script)
        self.folder = self.home / "batch results"
        # Source-only unittest runs also need an explicit version in the test namespace.
        if not queue._version():
            version = patch.object(queue, "_version", return_value="test-fp")
            version.start()
            self.addCleanup(version.stop)

    def args(self, *extra, seeds=(17, 18, 19, 20), shared=True):
        args = [self.script, "--workload", "signal-v1", "--queue", self.folder, "--seeds", *seeds, *extra]
        if shared:
            args.append("--interchangeable")
        return queue.options(list(map(str, args)))

    def use(self, *extra, **kwargs):
        return queue.run(self.args(*extra, **kwargs))

    def first(self, *extra):
        return self.use("--run", "--max-pairs", "1", *extra)

    def tree(self):
        return {p.relative_to(self.folder): sha256(p.read_bytes()).hexdigest()
                for p in self.folder.rglob("*") if p.is_file()}

    def test_preview_does_not_import_recipe_or_create_outputs(self):
        self.script.write_text("raise AssertionError('must not run')")
        result = self.use("--first", "cpu")
        self.assertTrue(result["preview"])
        self.assertEqual(result["remaining"], [{"mode":"cpu", "seeds":[17,18]},
                                                {"mode":"learn", "seeds":[19,20]}])
        self.assertFalse(self.folder.exists())

    def test_resume_and_completed_repeat(self):
        first = self.first()
        self.assertEqual(first["pairs"][0]["action"], "first")
        before = self.tree()
        self.assertEqual(self.use()["verified_existing"], 1)
        self.assertEqual(before, self.tree())
        result = self.use("--run", "--resume")
        self.assertEqual(result["pairs"][:1], first["pairs"])
        self.assertEqual(result["pairs"][1]["action"], "confirm")
        self.assertTrue(result["finished"])
        self.assertEqual(result["submitted"], 1)
        before = self.tree()
        with patch.object(queue, "_launch", side_effect=AssertionError("duplicate")):
            again = self.use("--run", "--resume")
        self.assertEqual((again["submitted"], again["verified_existing"]), (0, 2))
        self.assertEqual(again["queue_sha256"], result["queue_sha256"])
        self.assertEqual(self.tree(), before)

    def test_without_interchangeable_flag_evidence_is_separate(self):
        result = self.use("--run", shared=False)
        self.assertEqual([r["action"] for r in result["pairs"]], ["first", "first"])
        self.assertEqual(len({r["workload"] for r in result["pairs"]}), 2)

    def test_only_initial_pairs_are_fixed(self):
        result = self.use("--first", "cpu", "--run")
        self.assertEqual([r["mode"] for r in result["pairs"]], ["cpu", "learn"])
        self.assertEqual([r["devices"] for r in result["pairs"]], [[["cpu"],["cpu"]]]*2)

    def test_resume_rejects_rebinding_and_implicit_overwrite(self):
        self.first()
        before = self.tree()
        with patch.object(queue, "_launch", side_effect=AssertionError("started")):
            for change in (["--steps","1"], ["--workload","signal-v2"], ["--environment","new"],
                           ["--export","adapter"], ["--first","cpu"], ["--accelerator","mps"]):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "identity"):
                    self.use("--run", "--resume", *change)
            with self.assertRaisesRegex(ValueError, "identity"):
                self.use("--run", "--resume", shared=False)
            with self.assertRaisesRegex(ValueError, "identity"):
                self.use("--run", "--resume", seeds=(18,17,19,20))
            with self.assertRaisesRegex(ValueError, "explicitly"):
                self.use("--run")
            self.script.write_text(self.script.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "identity"):
                self.use("--run", "--resume")
        self.assertEqual(self.tree(), before)

    def test_verify_every_prior_artifact_before_starting_work(self):
        result = self.first()
        folder = self.folder / result["pairs"][0]["folder"]
        items = [self.folder/"queue.json", folder/"receipt.json", folder/"history"/queue._FILE,
                 folder/"models/seed-17.pt", folder/"models/seed-18.pt"]
        with patch.object(queue, "_launch", side_effect=AssertionError("started")):
            for target in items:
                original = target.read_bytes()
                with self.subTest(target=target):
                    target.write_bytes(original[:-1]+bytes([original[-1]^1]))
                    before = self.tree()
                    with self.assertRaises((ValueError, RuntimeError)):
                        self.use("--run", "--resume")
                    self.assertEqual(self.tree(), before)
                    target.write_bytes(original)
        self.assertEqual(self.use()["verified_existing"],1)

    def test_existing_timing_database_is_never_linked_or_mutated(self):
        result = self.use("--run")
        a,b = [self.folder/r["folder"]/"history"/queue._FILE for r in result["pairs"]]
        self.assertNotEqual(a.stat().st_ino,b.stat().st_ino)
        self.assertEqual(queue._sha(a),result["pairs"][0]["history_sha256"])
        self.assertEqual(queue._sha(b),result["pairs"][1]["history_sha256"])

    def test_writer_exclusion(self):
        self.first()
        before = self.tree()
        with queue._writer_lock(self.folder), self.assertRaises(RuntimeError):
            self.use("--run", "--resume")
        self.assertEqual(self.tree(), before)

    def test_failed_pair_is_not_a_saved_observation(self):
        # Fail after a fresh, valid result exists but before publishing the commit.
        first = self.first()
        launch = queue._launch
        def fail_after_export(*args):
            launch(*args)
            raise RuntimeError("interrupted after both exports")
        with patch.object(queue,"_launch",side_effect=fail_after_export), self.assertRaisesRegex(RuntimeError,"interrupted"):
            self.use("--run", "--resume")
        pending = self.use()
        self.assertEqual(pending["pairs"], first["pairs"])
        orphan = self.folder / pending["pending"]
        self.assertEqual(len(list((orphan/"models").glob("*.pt"))), 2)
        abandoned = (orphan/"history"/queue._FILE).read_bytes()
        before = self.tree()
        with self.assertRaisesRegex(ValueError,"Uncommitted"):
            self.use("--run", "--resume")
        self.assertEqual(self.tree(), before)
        last = self.use("--run", "--resume", "--retry-uncommitted")
        self.assertTrue(last["finished"])
        self.assertNotEqual(last["pairs"][-1]["folder"], pending["pending"])
        self.assertEqual(last["pairs"][1]["action"], "confirm")
        self.assertEqual((orphan/"history"/queue._FILE).read_bytes(), abandoned)

    def test_empty_retry_and_nonexistent_resume_rejected(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            self.use("--run","--resume")
        self.first()
        with self.assertRaisesRegex(ValueError,"No uncommitted"):
            self.use("--run","--resume","--retry-uncommitted")

    def test_launch_failure_keeps_a_pending_record(self):
        self.script.write_text("raise RuntimeError('bad input')")
        with self.assertRaisesRegex(RuntimeError, "bad input"):
            self.first()
        self.assertIsNotNone(self.use()["pending"])
        self.assertEqual(self.use()["completed"], 0)

    def test_bad_request_does_not_start(self):
        for opts in (("--first","cpu","cpu","cpu"), ("--first","joint"), ("--first","parallel"),
                     ("--first","accelerator"), ("--max-pairs","1"), ("--retry-uncommitted",),
                     ("--run","--max-pairs","0"), ("--steps","0"), ("--environment"," ")):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                self.args(*opts)
        for seeds in ((1,2,3), (1,2,1,3), (1,2**32+1), (-1,2)):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                self.args(seeds=seeds)
        self.assertFalse(self.folder.exists())

    def test_user_queue_head_is_strict_json(self):
        self.first()
        path = self.folder / queue.HEAD
        raw = path.read_bytes()
        path.write_bytes(b'{"pending":null,' + raw[1:])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.use("--run", "--resume")

    def test_rehashed_head_cannot_point_outside_queue(self):
        self.first()
        path = self.folder / queue.HEAD
        state = json.loads(path.read_bytes())
        state.pop("sha256")
        state["completed"][0]["folder"] = "../../outside"
        queue._store(self.folder, state)
        with self.assertRaisesRegex(ValueError,"identity"):
            self.use()

    @unittest.skipUnless(os.name == "posix", "checks local POSIX permissions")
    def test_private_namespace_and_no_symlinks(self):
        target = self.home / "redirect"
        target.mkdir(mode=0o700)
        self.folder.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.use("--run")
        self.assertEqual(list(target.iterdir()), [])
        self.folder.unlink()
        self.folder.mkdir()
        self.folder.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "private"):
            self.use("--run", "--resume")

    @unittest.skipUnless(os.name == "posix", "requires symlinks")
    def test_reject_symlinked_pair_and_history(self):
        first = self.first()
        folder = self.folder / first["pairs"][0]["folder"]
        for target in (folder, folder / "history", folder / "history"/queue._FILE):
            dest = self.home / "other"
            target.rename(dest)
            target.symlink_to(dest, target_is_directory=dest.is_dir())
            with self.assertRaises(ValueError):
                self.use()
            target.unlink()
            dest.rename(target)


if __name__ == "__main__":
    unittest.main()
