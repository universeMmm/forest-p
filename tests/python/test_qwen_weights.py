"""Use tiny, directly encoded safetensors so the tests require no torch or model downloads."""
from importlib.util import find_spec
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import qwen_weights as weights


EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
NORM = "model.norm.weight"


def _write(path, shapes):
    offset, header = 0, {"__metadata__": {"format": "pt"}}
    for name, shape in shapes.items():
        end = offset + 4 * prod(shape)
        header[name] = dict(shape=shape, dtype="F32", data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(offset))


@unittest.skipUnless(find_spec("safetensors"), "needs safetensors")
class QwenWeightTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.single = self.folder / "model.safetensors"
        self.index = self.folder / "model.safetensors.index.json"
        self.config = SimpleNamespace(vocab_size=7, hidden_size=4, num_hidden_layers=2, tie_word_embeddings=True,
                                      intermediate_size=12, num_attention_heads=2, num_key_value_heads=1)
        self.shapes = {EMBED: (7, 4), NORM: (4,)}
        for layer in range(2):
            prefix = f"model.layers.{layer}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                self.shapes[prefix + norm + ".weight"] = (4,)
            for projection, size in (("q", 4), ("k", 2), ("v", 2)):
                key = prefix + f"self_attn.{projection}_proj."
                self.shapes[key + "weight"] = (size, 4)
                self.shapes[key + "bias"] = (size,)
            self.shapes[prefix + "self_attn.o_proj.weight"] = (4, 4)
            self.shapes[prefix + "mlp.gate_proj.weight"] = (12, 4)
            self.shapes[prefix + "mlp.up_proj.weight"] = (12, 4)
            self.shapes[prefix + "mlp.down_proj.weight"] = (4, 12)

    def inspect(self):
        return weights.fingerprint(self.folder, self.config)

    def write_index(self, mapping):
        self.index.write_text(json.dumps(dict(metadata={}, weight_map=mapping)), encoding="utf-8")

    def shards(self):
        names = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
        mapping = {key: names[i % 2] for i, key in enumerate(self.shapes)}
        for name in names:
            _write(self.folder / name, {k: v for k, v in self.shapes.items() if mapping[k] == name})
        self.write_index(mapping)
        return mapping

    def test_single_digest_is_relocatable_and_covers_payload(self):
        _write(self.single, self.shapes)
        result = self.inspect()
        self.assertEqual(set(result), {"sha256", "files", "bytes", "tensors"})
        self.assertRegex(result["sha256"], "^[0-9a-f]{64}$")
        self.assertEqual((result["files"], result["bytes"], result["tensors"]), (1, self.single.stat().st_size, 26))
        snapshot = self.folder / "private-path"
        snapshot.mkdir()
        (snapshot / self.single.name).write_bytes(self.single.read_bytes())
        self.assertEqual(weights.fingerprint(snapshot, self.config), result)
        self.single.write_bytes(self.single.read_bytes()[:-1] + b"\x01")
        self.assertNotEqual(self.inspect()["sha256"], result["sha256"])

    def test_hf_cache_blob_symlinks(self):
        mapping = self.shards()
        result = self.inspect()
        snapshot = self.folder / "snapshots" / "revision"
        blobs = self.folder / "blobs"
        snapshot.mkdir(parents=True)
        blobs.mkdir()
        for i, name in enumerate([self.index.name, *set(mapping.values())]):
            blob = blobs / str(i)
            (self.folder / name).rename(blob)
            try:
                (snapshot / name).symlink_to(Path("../../blobs") / str(i))
            except OSError:
                self.skipTest("requires symlink support")
        self.assertEqual(weights.fingerprint(snapshot, self.config), result)

    def test_index_order_independent_and_counts_only_weights(self):
        mapping = self.shards()
        result = self.inspect()
        self.assertEqual((result["files"], result["tensors"]), (2, 26))
        self.assertEqual(result["bytes"], sum((self.folder / n).stat().st_size for n in set(mapping.values())))
        metadata = dict(total_size=sum(4 * prod(shape) for shape in self.shapes.values()))
        data = dict(metadata=metadata, weight_map=dict(reversed(mapping.items())))
        self.index.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.assertEqual(self.inspect(), result)
        _write(self.single, self.shapes)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.inspect()

    def test_shard_metadata_must_be_an_object_for_transformers(self):
        mapping = self.shards()
        for data in ({}, {"metadata": None}, {"metadata": []}, {"metadata": 1}):
            self.index.write_text(json.dumps(dict(data, weight_map=mapping)), encoding="utf-8")
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "metadata"):
                self.inspect()

    def test_missing_wrong_extra_and_duplicate_keys(self):
        mapping = self.shards()
        for update in ({EMBED: "missing.safetensors"}, {EMBED: mapping[NORM]},
                       {"invented": mapping[EMBED]}, {EMBED: None}):
            wrong = dict(mapping, **update)
            if wrong[EMBED] is None:
                del wrong[EMBED]
            self.write_index(wrong)
            with self.subTest(update=update), self.assertRaises(ValueError) as caught:
                self.inspect()
            self.assertNotIn(str(self.folder), str(caught.exception))
        self.write_index(mapping)
        _write(self.folder / mapping[EMBED], self.shapes)
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.inspect()

    def test_duplicate_json_names_in_index_or_safetensors_header(self):
        self.index.write_text('{"weight_map":{"key":"a.safetensors","key":"b.safetensors"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.inspect()
        self.index.unlink()
        raw = b'{"key":{},"key":{}}'
        self.single.write_bytes(len(raw).to_bytes(8, "little") + raw)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.inspect()

    def test_unsafe_shard_names_rejected_before_open(self):
        for name in ("../model.safetensors", "/private/model.safetensors", "sub/name.safetensors",
                     r"..\private.safetensors", r"C:\private.safetensors", "C:secret.safetensors",
                     "prefix:secret.safetensors", "nul.safetensors", "CoM1.safetensors", "bad.bin", None):
            self.write_index({EMBED: name})
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Invalid Qwen shard"):
                self.inspect()
        self.write_index({"first": "A.safetensors", "second": "a.safetensors"})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.inspect()

    def test_all_required_parameters_and_dimensions(self):
        for key, shape in self.shapes.items():
            wrong = self.shapes.copy()
            del wrong[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                _write(self.single, wrong)
                self.inspect()
            for i in range(len(shape)):
                other = (*shape[:i], shape[i] + 1, *shape[i+1:])
                with self.subTest(wrong_shape=key, axis=i), self.assertRaises(ValueError):
                    _write(self.single, {**self.shapes, key: other})
                    self.inspect()

    def test_consistent_index_cannot_hide_missing_parameters(self):
        del self.shapes["model.layers.0.mlp.gate_proj.weight"]
        self.shards()
        with self.assertRaisesRegex(ValueError, "gate_proj"):
            self.inspect()

    def test_tied_and_untied_output_head(self):
        _write(self.single, {**self.shapes, HEAD: (7, 4)})
        self.assertEqual(self.inspect()["tensors"], 27)
        self.config.tie_word_embeddings = False
        _write(self.single, self.shapes)
        with self.assertRaisesRegex(ValueError, "output head"):
            self.inspect()
        _write(self.single, {**self.shapes, HEAD: (6, 4)})
        with self.assertRaisesRegex(ValueError, "output head"):
            self.inspect()
        _write(self.single, {**self.shapes, HEAD: (7, 4)})
        self.assertEqual(self.inspect()["tensors"], 27)

    def test_sliding_window_and_head_dimensions(self):
        self.config.layer_types = ["full_attention", "sliding_attention"]
        self.config.use_sliding_window = True
        self.config.sliding_window = 16
        self.config.head_dim = None
        _write(self.single, self.shapes)
        self.assertEqual(self.inspect()["tensors"], 26)
        self.config.head_dim = 4
        with self.assertRaisesRegex(ValueError, "q_proj"):
            self.inspect()
        for name, shape in self.shapes.items():
            if ".self_attn.o_proj." in name:
                self.shapes[name] = (4, 8)
            elif ".self_attn." in name:
                self.shapes[name] = (shape[0] * 2, *shape[1:])
        _write(self.single, self.shapes)
        self.assertEqual(self.inspect()["tensors"], 26)

    def test_unreadable_or_truncated_data(self):
        for invalid in (b"", b"not a valid header", b"{broken", (2**40).to_bytes(8, "little")):
            self.single.write_bytes(invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.inspect()
        _write(self.single, self.shapes)
        self.single.write_bytes(self.single.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.inspect()

    def test_bounded_reads_and_reject_changes_during_inspection(self):
        _write(self.single, self.shapes)
        result = self.inspect()
        with patch.object(weights, "_BLOCK", 13):
            self.assertEqual(self.inspect(), result)
        stamp = weights._stamp(self.single)
        with patch.object(weights, "_stamp", side_effect=[stamp, (*stamp[:3], 1)]):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.inspect()
