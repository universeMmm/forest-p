"""Offline loss semantics, plus end-to-end training when HF extras are installed."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p.hf import causal_lm_loss, classification_loss, qv_lora
from forest_p.hybrid import HybridTrainer
from forest_p.training import TrainingJob


class HuggingFaceLossTests(unittest.TestCase):
    def test_shift_ignores_padding_and_respects_prompt_mask_without_mutation(self):
        logits = torch.randn(2, 5, 7, generator=torch.Generator().manual_seed(42), requires_grad=True)
        batch = dict(input_ids=torch.tensor([[0, 0, 3, 1, 2], [1, 2, 4, 5, 0]]),
                     attention_mask=torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 0]]),
                     labels=torch.tensor([[0, 0, 3, 1, 2], [-100, -100, -100, 5, 0]]))
        original = deepcopy(batch)

        def forward(**inputs):
            self.assertNotIn("labels", inputs)
            self.assertFalse(inputs["use_cache"])
            self.assertTrue(inputs["return_dict"])
            return SimpleNamespace(logits=logits)

        value, count = causal_lm_loss(forward, batch)
        reference = torch.nn.functional.cross_entropy(
            logits[[0, 0, 1], [2, 3, 2]], torch.tensor([1, 2, 5]), reduction="sum"
        )
        self.assertEqual(count.item(), 3)
        torch.testing.assert_close(value, reference)
        torch.testing.assert_close(batch, original)

    def test_empty_targets_skip_adamw(self):
        def batch(step, start, stop, device):
            n = stop - start
            return dict(input_ids=torch.ones(n, step + 1, dtype=torch.long, device=device),
                        labels=torch.full((n, step + 1), -100, dtype=torch.long, device=device))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(2))

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.p.expand(*input_ids.shape, 2))

        job = TrainingJob(Model, lambda model: torch.optim.AdamW(model.parameters(), weight_decay=1.),
                          batch, causal_lm_loss, steps=2, batch_size=3, microbatch_size=2, normalization="tokens")
        result = job.run(device="cpu")
        self.assertEqual(result.report["valid_tokens"], 0)
        self.assertEqual(result.report["optimizer_steps"], 0)
        self.assertFalse(result.optimizer.state)
        torch.testing.assert_close(result.model.p, torch.ones(2))

    def test_classification_and_invalid_layouts(self):
        scores = torch.tensor([[2., 1.], [3., 4.]])
        loss, count = classification_loss(lambda **kw: SimpleNamespace(logits=scores),
                                          {"labels": torch.tensor([0, -100])})
        self.assertEqual(count.item(), 1)
        torch.testing.assert_close(loss, -scores.log_softmax(1)[0, 0])
        with self.assertRaisesRegex(ValueError, "int64 labels"):
            classification_loss(None, {"labels": torch.ones(1)})
        with self.assertRaisesRegex(ValueError, "attention_mask"):
            causal_lm_loss(None, {"input_ids": torch.ones(1, 4, dtype=torch.long), "attention_mask": scores})
        with self.assertRaisesRegex(ValueError, "separate q_proj"):
            qv_lora(torch.nn.Linear(1, 1))


@unittest.skipUnless(find_spec("transformers") is not None, "requires forest-p[hf]")
class HuggingFaceModelTests(unittest.TestCase):
    def test_training_job_matches_hf_full_batch(self):
        import transformers
        from examples.train_hf import batch, make_model, BATCH_SIZE, MODEL_CLASSES, SEED
        from forest_p import backend_info, training_report
        from forest_p.diagnostics import model_compatibility

        for name in MODEL_CLASSES:
            with self.subTest(model=name):
                if name.startswith("deepseek") and not hasattr(transformers, MODEL_CLASSES[name]):
                    self.skipTest(f"Transformers {transformers.__version__} lacks native {name}")
                classifier = name == "bert"
                model_factory = partial(make_model, name)
                get_data = partial(batch, classifier=classifier)
                loss = classification_loss if classifier else causal_lm_loss
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(SEED)
                    reference = model_factory()
                sample = get_data(0, 0, BATCH_SIZE, "cpu")
                if not classifier:
                    sample["labels"] = sample["input_ids"].masked_fill(sample["attention_mask"] == 0, -100)
                objective = reference(**sample).loss
                objective.backward()
                torch.optim.SGD(reference.parameters(), lr=.1).step()
                job = TrainingJob(model_factory, lambda model: torch.optim.SGD(model.parameters(), lr=.1),
                                  get_data, loss, steps=1, batch_size=BATCH_SIZE, microbatch_size=2,
                                  normalization="tokens", seed=SEED)
                actual = job.run(device="cpu")
                self.assertEqual(actual.report["valid_tokens"], BATCH_SIZE if classifier else 19)
                self.assertAlmostEqual(actual.report["history"][0]["loss"], objective.item(), places=5)
                torch.testing.assert_close(actual.model.state_dict(), reference.state_dict(), atol=1.e-6, rtol=1.e-5)
                self.assertEqual(backend_info("cpu")["implementation"], "pytorch")
                self.assertEqual(training_report(actual.optimizer), {"device": "cpu", "workloads": []})
                if name in ("gpt2", "llama", "deepseek_v2", "deepseek_v3"):
                    self.assertIs(actual.model.get_input_embeddings().weight, actual.model.get_output_embeddings().weight)
                    shared = model_compatibility(actual.model)["parameters"]["shared"]
                    self.assertTrue(any("lm_head.weight" in aliases for aliases in shared))
                if name.startswith("deepseek"):
                    # Tiny DeepSeek configs exercise the router and experts in their only layer.
                    for part in (".mlp.gate.", ".mlp.experts."):
                        self.assertTrue(any(part in key and p.grad is not None and p.grad.abs().sum().item() > 0
                                            for key, p in reference.named_parameters()))

    @unittest.skipUnless(find_spec("peft") is not None, "requires forest-p[lora]")
    def test_local_text_finetuning_saves_verified_adapter_and_validation(self):
        from examples.finetune_qwen import train
        from examples.train_hf import make_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = SimpleNamespace(model_dir=path / "model", output=path / "output",
                                   train=path / "train.txt", validation=path / "validation.txt",
                                   device="cpu", steps=2, batch_size=2, microbatch_size=1,
                                   max_length=5, lr=1.e-4, seed=737)
            vocab = ["[PAD]", "[UNK]", "[EOS]", "oak", "elm", "pine", "ash"]
            backend = Tokenizer(WordLevel({token: i for i, token in enumerate(vocab)}, unk_token="[UNK]"))
            backend.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]", pad_token="[PAD]",
                                                unk_token="[UNK]")
            make_model("qwen2").save_pretrained(args.model_dir)
            tokenizer.save_pretrained(args.model_dir)
            args.train.write_text("oak elm pine ash oak\n\nelm\nash pine\n", encoding="utf-8")
            args.validation.write_text("pine ash\nelm oak elm\n", encoding="utf-8")
            report = train(args)
            self.assertEqual(json.loads((args.output / "report.json").read_text()), report)
            self.assertTrue((args.output / "adapter" / "adapter_model.safetensors").is_file())
            self.assertTrue(report["frozen_verified"])
            self.assertEqual(report["trainable_parameters"], 896)
            self.assertEqual(report["valid_tokens"], 11)  # four, one, two, then repeat the first row
            self.assertEqual(report["validation_tokens"], 5)
            self.assertEqual(report["validation_after"], report["validation_reloaded"])
            self.assertEqual(report["reload_max_logit_difference"], 0.)
            with self.assertRaisesRegex(ValueError, "new output"):
                train(args)
            args.checkpoint_dir, args.checkpoint_interval = path / "checkpoints", 2
            args.resume, args.steps, args.output = False, 1, path / "partial"
            partial = train(args)
            self.assertGreater(partial["checkpoint_bytes"], 0)
            saved = torch.load(next(args.checkpoint_dir.rglob("*.pt")), weights_only=True)
            self.assertTrue(all((name in saved["model"]) == active for name, _, _, active in saved["schema"]["params"]))
            args.resume, args.steps, args.output = True, 2, path / "resumed"
            resumed = train(args)
            self.assertEqual(resumed["resumed_from_step"], 1)
            for field in ("adapter_sha256", "validation_after", "training_losses", "valid_tokens"):
                self.assertEqual(resumed[field], report[field])
            if torch.distributed.is_available():
                args.cluster = True
                with self.assertRaisesRegex(ValueError, "No intact checkpoint"):
                    train(SimpleNamespace(**dict(vars(args), device="auto", output=path / "wrong-launcher")))
                for full in (False, True):
                    with self.subTest(include_frozen=full):
                        args.include_frozen = full
                        args.steps, args.resume, args.device = 1, False, "cpu"
                        args.output = path / f"cluster-{full}-first"
                        start = train(args)
                        self.assertEqual(start["route"]["source"], "manual")
                        self.assertIs(start["omit_frozen"], not full)
                        args.steps, args.resume, args.device = 2, True, "auto"
                        for index, added in enumerate((1, 0)):
                            args.output = path / f"cluster-{full}-{index}"
                            saved = train(args)
                            self.assertEqual(saved["route"]["source"], "checkpoint")
                            self.assertEqual(saved["route"]["probe_steps"], 0)
                            self.assertEqual(saved["route"]["completed_steps"], added)
                            self.assertEqual(saved["route"]["checkpoint_cursor_hint"], 2 - added)
                            self.assertEqual(saved["device"], "cpu")
                            for field in ("adapter_sha256", "validation_after", "training_losses", "valid_tokens"):
                                self.assertEqual(saved[field], report[field])
                args.cluster, args.include_frozen, args.device = False, False, "cpu"
            args.output = path / "incompatible"
            args.train.write_text("pine oak\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No intact checkpoint"):
                train(args)

    @unittest.skipUnless(find_spec("peft") is not None, "requires forest-p[lora]")
    def test_two_cpu_replicas_freeze_base_and_reload_qwen_lora_from_local_weights(self):
        from examples.train_hf import batch, make_model, optimizer, BATCH_SIZE
        from peft import PeftModel

        base = make_model("qwen2")
        wrapped = qv_lora(deepcopy(base))
        active = [name for name, p in wrapped.named_parameters() if p.requires_grad]
        self.assertEqual(len(active), 4)
        self.assertEqual(sum(p.numel() for p in wrapped.parameters() if p.requires_grad), 896)
        for name in active:
            self.assertRegex(name, r"\.[qv]_proj\.lora_[AB]\.")
        store = local_test_store(timeout=30)
        replicas = [deepcopy(wrapped), deepcopy(wrapped)]

        def train(rank):
            model = replicas[rank]
            trainer = HybridTrainer(model, optimizer(model) if rank == 0 else None,
                                    store, rank=rank, world_size=2, device="cpu", prefix="qv", frozen_base=True)
            try:
                self.assertEqual(trainer.report()["frozen_base"]["raw_state_bytes"],
                                 896 * 4 + sum(b.numel() * b.element_size() for b in model.buffers()))
                def compute(start, stop):
                    return causal_lm_loss(model, batch(0, start, stop, "cpu", classifier=False))

                return trainer.step(BATCH_SIZE, compute, normalization="tokens", microbatch_size=2)
            finally:
                trainer.close()

        with ThreadPoolExecutor(2) as pool:
            for row in pool.map(train, [0, 1]):
                self.assertEqual(row["valid_tokens"], 19)
        trained, peer = replicas
        torch.testing.assert_close(trained.state_dict(), peer.state_dict(), atol=0, rtol=0)
        initial = wrapped.state_dict()
        changed = {key for key, value in trained.state_dict().items() if not torch.equal(value, initial[key])}
        self.assertTrue(changed)
        self.assertTrue(changed.issubset(active))
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = Path(tmp) / "base", Path(tmp) / "adapter"
            base.save_pretrained(source)
            trained.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            model = make_model("qwen2", source)
            restored = PeftModel.from_pretrained(model, adapter, local_files_only=True)
            data = batch(-1, 0, 2, "cpu", classifier=False)
            with torch.no_grad():
                expected = trained.eval()(**data, use_cache=False).logits
                actual = restored.eval()(**data, use_cache=False).logits
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "matching local model"):
                make_model("gpt2", source)
