"""Indexed token access, uneven shards, masked examples and the installed HF recipe."""
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks._test_support import setUpModule, torch
from forest_p.__main__ import main
from forest_p.hf import TokenBatches, causal_lm_loss
from forest_p.training import TrainingJob


class Rows:
    def __init__(self, values):
        self.rows = values
        self.reads = []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        self.reads.append(index)
        return self.rows[index]


class TokenPlanTests(unittest.TestCase):
    def setUp(self):
        self.rows = Rows([{"input_ids": [1, 2]}, {"input_ids": [3]}, {"input_ids": [3, 4, 5]}])
        self.batch = TokenBatches(self.rows, [2, 1, 3], 2, "causal_lm", 0, order=[1, 2, 0])

    def test_freezes_order_and_lengths_without_reading_rows(self):
        order = [1, 2, 2, 1, 0]
        lengths = [2, 1, 3]
        batch = replace(self.batch, order=order, lengths=lengths, pad_to_multiple_of=2)
        lengths.clear()
        order.clear()
        self.assertEqual(batch.order, (1, 2, 2, 1, 0))
        self.assertEqual(batch.step_classes, (4, 4, 2))
        self.assertEqual(batch.steps, 3)
        self.assertNotIn("input_ids", repr(batch))
        self.assertNotEqual(batch.plan_sha256, self.batch.plan_sha256)
        self.assertNotEqual(batch.plan_sha256, replace(batch, order=(2, 1, 2, 1, 0)).plan_sha256)
        self.assertEqual(self.rows.reads, [])

    def test_rejects_invalid_metadata_before_any_sample_access(self):
        for options in (dict(lengths=[1]), dict(lengths=[1, 0, 2]), dict(batch_size=0), dict(order=[3]),
                        dict(order=[False]), dict(order=[]), dict(pad_token_id=-1),
                        dict(pad_to_multiple_of=0), dict(task="other"), dict(lengths=[True, 2, 3])):
            with self.subTest(**options), self.assertRaises(ValueError):
                replace(self.batch, **options)
        for index in ((2, 0, 1), (-1, 0, 1), (0, 0, 3), (0, 1, 0), (0, False, 1)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.batch(*index, "cpu")
        self.assertEqual(self.rows.reads, [])

    def test_init_writes_distinct_editable_templates_without_importing_them(self):
        with TemporaryDirectory() as folder:
            for model in ("bert", "gpt2", "qwen2", "qwen2-lora"):
                target = Path(folder) / (model + ".py")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["init", str(target), "--template", model]), 0)
                source = target.read_text(encoding="utf-8")
                self.assertIn(f'MODEL = "{model}"', source)
                compile(source, str(target), "exec")

    def test_plan_contract_covers_order_even_when_batch_widths_match(self):
        job = TrainingJob(self.fail, self.fail, self.batch, self.fail, steps=2, batch_size=2,
                          normalization="tokens")
        self.assertEqual(job.step_classes, (3, 2))
        other = replace(job, batch=replace(self.batch, order=[2, 1, 0]))
        self.assertNotEqual(job.local("input").policy.contract(), other.local("input").policy.contract())
        for options in (dict(batch_size=3), dict(normalization="samples"), dict(steps=3),
                        dict(step_classes=(8, 8))):
            with self.subTest(**options), self.assertRaises(ValueError):
                replace(job, **options)


@unittest.skipIf(torch is None, "requires torch")
class TokenShardTests(unittest.TestCase):
    setUp = TokenPlanTests.setUp

    def test_reads_only_selected_indices_and_tail_is_target_free(self):
        left = self.batch(0, 0, 1, "cpu")
        self.assertEqual(self.rows.reads, [1])
        self.assertEqual(left["input_ids"].tolist(), [[3, 0, 0]])
        self.assertEqual(left["labels"].tolist(), [[3, -100, -100]])
        right = self.batch(0, 1, 2, "cpu")
        self.assertEqual(self.rows.reads, [1, 2])
        together = self.batch(0, 0, 2, "cpu")
        for k in together:
            torch.testing.assert_close(torch.cat([left[k], right[k]]), together[k])
        tail = self.batch(1, 0, 2, "cpu")
        self.assertEqual(tail["labels"].tolist(), [[1, 2], [-100, -100]])
        self.assertEqual(tail["attention_mask"].tolist(), [[1, 1], [1, 0]])
        self.assertEqual(self.rows.reads, [1, 2, 1, 2, 0])
        self.assertEqual(self.batch(1, 0, 0, "cpu")["input_ids"].shape, (0, 2))

    def test_bert_labels_and_token_types_survive_padding(self):
        data = [{"input_ids": [1, 3], "token_type_ids": [0, 1], "labels": 0},
                {"input_ids": [2], "token_type_ids": [1], "labels": -100}]
        callback = TokenBatches(data, (2, 1), 3, "classification", 7)
        batch = callback(0, 0, 3, "cpu")
        self.assertEqual(batch["labels"].tolist(), [0, -100, -100])
        self.assertEqual(batch["input_ids"].tolist(), [[1, 3], [2, 7], [7, 7]])
        self.assertEqual(batch["token_type_ids"].tolist(), [[0, 1], [1, 0], [0, 0]])

    def test_prompt_and_padding_never_become_targets(self):
        from types import SimpleNamespace
        rows = [dict(input_ids=[0, 1, 2, 3, 0], attention_mask=[False, True, True, True, False],
                     labels=[0, 1, -100, 3, 0])]
        data = TokenBatches(rows, (5,), 2, "causal_lm", 0, pad_to_multiple_of=4)(0, 0, 2, "cpu")
        scores = torch.randn(2, 8, 4)
        total, count = causal_lm_loss(lambda **kw: SimpleNamespace(logits=scores), data)
        self.assertEqual(count.item(), 1)
        torch.testing.assert_close(total, -scores[0, 2].log_softmax(0)[3])

    def test_changed_lengths_and_bad_values_fail_at_read(self):
        for row in (dict(input_ids=[1]), dict(input_ids=[0., 1.]), dict(input_ids=[1, -1]),
                    dict(input_ids=[1, 2], labels=[-1, -1]), dict(input_ids=[1, 2], labels=1),
                    dict(input_ids=[1, 2], attention_mask=[1, 2]), dict(input_ids=[1, 2], extra="x")):
            self.rows.rows[0] = row
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.batch(1, 0, 1, "cpu")
        self.rows.rows[0] = {"input_ids": [1, 2]}
        with self.assertRaisesRegex(ValueError, "labels"):
            replace(self.batch, task="classification")(1, 0, 1, "cpu")


@unittest.skipUnless(torch is not None and torch.distributed.is_available() and find_spec("transformers"),
                     "requires torch and transformers")
class TemplateTrainingTests(unittest.TestCase):
    def cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([str(a) for a in args]), 0)
        return json.loads(output.getvalue())

    def exercise(self, model):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "recipe.py"
            self.cli("init", target, "--template", model)
            extra = ["--omit-frozen"] if model == "qwen2-lora" else []
            args = [target, "--checkpoint-dir", Path(folder) / "state", *extra]
            prefix = self.cli("train", *args, "--device", "cpu", "--require-check", "--steps", 2)
            self.assertEqual(prefix["optimizer_steps"], 1)
            preview = self.cli("plan", *args, "--resume")["preview"]
            self.assertEqual(preview["remaining_hint"]["counts"], [1, 0, 1])
            resumed = self.cli("resume", *args, "--require-check")
            self.assertEqual(resumed["resumed_from_step"], 2)
            self.assertEqual(resumed["optimizer_steps"], 3)
            self.assertEqual(resumed["valid_tokens"], 13 if model == "bert" else 62)
            self.assertTrue(resumed["quality_ok"])
            self.assertLessEqual(resumed["check"]["max_state_difference"], .0002)

    def test_bert(self):
        self.exercise("bert")

    def test_gpt2(self):
        self.exercise("gpt2")

    def test_qwen2(self):
        self.exercise("qwen2")

    def test_different_indices_with_the_same_width_invalidate_checkpoints(self):
        from forest_p import _hf_starter
        with TemporaryDirectory() as folder:
            job = _hf_starter.make_job()
            replace(job, steps=1).local("bert", device="cpu", checkpoint_dir=folder).run()
            order = [1, 0, *range(2, len(job.batch.order))]
            changed = replace(job, batch=replace(job.batch, order=order))
            plan = changed.local("bert", checkpoint_dir=folder, resume=True)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                plan.preview()
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                plan.run()

    @unittest.skipUnless(find_spec("peft"), "requires PEFT")
    def test_lora(self):
        self.exercise("qwen2-lora")
