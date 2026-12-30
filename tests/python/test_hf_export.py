"""Offline Q/V export, without training or a second base model."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from forest_p.hf import export_qv_adapter, qv_lora


class DestinationTests(unittest.TestCase):
    def test_existing_files_and_directories_are_preserved_before_loading_extras(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            empty, original = folder / "empty", folder / "existing"
            empty.mkdir()
            original.write_bytes(b"private")
            for destination in (empty, original):
                with self.assertRaises(FileExistsError):
                    export_qv_adapter(None, destination)
            self.assertEqual(list(empty.iterdir()), [])
            self.assertEqual(original.read_bytes(), b"private")

    def test_publish_never_replaces_a_racing_empty_directory(self):
        from forest_p.hf import _publish_adapter

        with tempfile.TemporaryDirectory() as tmp:
            stage, path = Path(tmp, "stage"), Path(tmp, "adapter")
            stage.mkdir()
            (stage / "data").write_bytes(b"staged")
            path.mkdir()
            with self.assertRaises(FileExistsError):
                _publish_adapter(stage, path)
            self.assertEqual(list(path.iterdir()), [])
            self.assertEqual((stage / "data").read_bytes(), b"staged")


@unittest.skipUnless(find_spec("peft") and find_spec("torch"), "requires forest-p[lora]")
class AdapterExportTests(unittest.TestCase):
    def setUp(self):
        from examples.train_hf import make_model
        import torch

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "adapter")
        with torch.random.fork_rng(devices=[]):
            self.model = qv_lora(make_model("qwen2"), rank=4, alpha=8)

    def test_export_matches_peft_keys_weights_and_metadata(self):
        import torch
        from peft import PeftConfig, get_peft_model_state_dict
        from safetensors.torch import load_file

        cfg = self.model.peft_config["default"]
        before = cfg.to_dict()
        expected = get_peft_model_state_dict(self.model, save_embedding_layers=False)
        with patch.object(self.model, "state_dict", side_effect=AssertionError("Collected the full base")):
            result = export_qv_adapter(self.model, str(self.path))
        self.assertTrue(self.model.training)
        self.assertEqual(cfg.to_dict(), before)
        self.assertEqual({p.name for p in self.path.iterdir()}, {"adapter_config.json", "adapter_model.safetensors"})
        config = PeftConfig.from_pretrained(self.path, local_files_only=True)
        self.assertEqual((config.r, config.lora_alpha, config.inference_mode), (4, 8, True))
        self.assertEqual(set(config.target_modules), {"q_proj", "v_proj"})
        path = self.path / "adapter_model.safetensors"
        saved = load_file(path)
        self.assertEqual(saved.keys(), expected.keys())
        for key, tensor in saved.items():
            self.assertEqual(tensor.dtype, expected[key].dtype)
            self.assertTrue(torch.equal(tensor, expected[key]))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), dict(
            tensor_count=4, parameter_count=448, bytes=path.stat().st_size,
            sha256=sha256(path.read_bytes()).hexdigest(),
            config_sha256=sha256((self.path / "adapter_config.json").read_bytes()).hexdigest()))

    def test_extra_trainable_parameter_or_nonfinite_weight_is_rejected(self):
        import torch

        embedding = self.model.get_input_embeddings().weight
        embedding.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "extra trainable"):
            export_qv_adapter(self.model, self.path)
        embedding.requires_grad_(False)
        with torch.no_grad():
            next(p for p in self.model.parameters() if p.requires_grad).fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            export_qv_adapter(self.model, self.path)
        self.assertFalse(self.path.exists())

    def test_multiple_adapters_or_changed_projection_scale_are_rejected(self):
        cfg = self.model.peft_config["default"]
        with patch.dict(self.model.peft_config, other=cfg), self.assertRaisesRegex(ValueError, "single default"):
            export_qv_adapter(self.model, self.path)
        with patch.object(cfg, "lora_alpha", 10), self.assertRaisesRegex(ValueError, "scaling"):
            export_qv_adapter(self.model, self.path)
        self.assertFalse(self.path.exists())

    def test_incomplete_or_altered_artifacts_are_not_published(self):
        from safetensors.torch import save_file

        for fault in ("changed", "missing", "extra", "dtype", "configuration", "broken"):
            def corrupt(tensors, filename, **kwargs):
                name = next(iter(tensors))
                if fault == "changed":
                    tensors[name].add_(1.)
                elif fault == "missing":
                    tensors.pop(name)
                elif fault == "extra":
                    tensors["embedding.weight"] = tensors[name].clone()
                elif fault == "dtype":
                    tensors[name] = tensors[name].double()
                elif fault == "configuration":
                    Path(filename).with_name("adapter_config.json").write_bytes(b"{}")
                elif fault == "broken":
                    Path(filename).write_bytes(b"truncated")
                    return
                save_file(tensors, filename, **kwargs)

            with (self.subTest(fault=fault), patch("safetensors.torch.save_file", side_effect=corrupt),
                  self.assertRaises(ValueError)):
                export_qv_adapter(self.model, self.path)
            self.assertEqual(list(self.path.parent.iterdir()), [])
