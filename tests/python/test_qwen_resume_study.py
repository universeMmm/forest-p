"""The local Qwen receipt must show observed progress and matching state."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import validate_qwen_resume as study


class QwenResumeStudyTests(unittest.TestCase):
    def run_study(self, mutate=lambda name, row: None, include_frozen=True):
        def invoke(command, **kwargs):
            arg = lambda flag: command[command.index(flag)+1]
            out = Path(arg("--output"))
            name = out.name
            steps = int(arg("--steps"))
            resume = "--resume" in command
            full = "--include-frozen" in command
            self.assertEqual(arg("--device"), "auto" if resume else "cpu")
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            report = dict(device="cpu", model="qwen2", layers=1, rank=8, alpha=16, targets=["q_proj", "v_proj"],
                          seed=737, lr=.0001, trainable_parameters=32, batch_size=2, microbatch_size=1, max_length=32,
                          validation_tokens=10, frozen_sha256="1"*64, validation_before=4., frozen_verified=True,
                          optimizer_steps=steps, valid_tokens=steps*8, validation_after=3., validation_reloaded=3.,
                          adapter_sha256=str(steps)*64, training_losses=[3.4, 3.1][:steps])
            if name != "baseline":
                self.assertIn("--cluster", command)
                cursor = {"prefix": 0, "resumed": 1, "complete": 2}[name]
                self.assertEqual(resume, cursor > 0)
                checkpoint = Path(arg("--checkpoint-dir")) / f"{steps}.pt"
                checkpoint.parent.mkdir(exist_ok=True)
                if steps > cursor:
                    checkpoint.write_bytes(b"state" if full else b"x")
                report.update(omit_frozen=not full, resumed_from_step=cursor, checkpoint_bytes=checkpoint.stat().st_size,
                              route=dict(source="checkpoint" if resume else "manual", completed_steps=steps-cursor,
                                         probe_steps=0, checkpoint_cursor_hint=cursor or None, selection_seconds=.01))
            mutate(name, report)
            (out/"adapter").mkdir(parents=True)
            (out/"adapter"/"adapter_model.safetensors").write_bytes(b"adapter")
            (out/"report.json").write_text(json.dumps(report))

        with (TemporaryDirectory() as tmp, patch.object(study.subprocess, "run", side_effect=invoke),
              patch.object(study, "perf_counter", side_effect=range(14))):
            return study.compare(Path(tmp), Path(tmp), include_frozen=include_frozen)

    def test_fresh_prefix_resume_and_finished_job_for_both_formats(self):
        report = self.run_study()
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["runs"]), {"baseline", "full", "compact"})
        for label in ("full", "compact"):
            self.assertEqual(report["runs"][label]["complete"]["route"]["completed_steps"], 0)
        self.assertNotIn("full", self.run_study(include_frozen=False)["runs"])

    def test_reject_missing_cursor_drift_or_false_route(self):
        for change in (lambda row: row.update(adapter_sha256="a"*64), lambda row: row.update(valid_tokens=0),
                       lambda row: row.update(frozen_sha256="e"*64), lambda row: row.update(validation_after=4.),
                       lambda row: row["route"].update(completed_steps=1),
                       lambda row: row["route"].update(source="cache"),
                       lambda row: row["route"].update(probe_steps=1),
                       lambda row: row.update(checkpoint_bytes=999)):
            with self.subTest(mutate=change), self.assertRaises(ValueError):
                self.run_study(lambda name, row: change(row) if name == "complete" else None)
