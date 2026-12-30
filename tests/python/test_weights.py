"""Inference weights use the standard PyTorch reader without requiring the trainer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p._weights import export_weights


class ExportWeightsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "model.pt"

    def test_strict_reload_and_shared_parameters(self):
        def model():
            network = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 4))
            network[2].weight = network[0].weight
            network.register_buffer("omitted", torch.ones(3), persistent=False)
            return network

        trained = model()
        x = torch.randn(3, 4)
        optimizer = torch.optim.SGD(trained.parameters(), lr=.1, momentum=.9)
        trained(x).square().mean().backward()
        optimizer.step()
        path = self.root / "nested" / "weights.pt"
        receipt = export_weights(trained, path)
        self.assertEqual(receipt, dict(format="state_dict", bytes=path.stat().st_size,
                                       sha256=sha256(path.read_bytes()).hexdigest(), tensors=len(trained.state_dict())))
        self.assertEqual(list(path.parent.iterdir()), [path])
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.assertEqual(state._metadata, trained.state_dict()._metadata)
        self.assertEqual(state.keys(), trained.state_dict().keys())
        self.assertNotIn("omitted", state)
        self.assertIs(state["0.weight"], state["2.weight"])
        self.assertTrue(all(t.device.type == "cpu" and not t.requires_grad for t in state.values()))
        recovered = model()
        recovered.load_state_dict(state, strict=True)
        self.assertTrue(torch.equal(trained.eval()(x), recovered.eval()(x)))

    def test_contiguous_slices_exclude_backing_storage(self):
        backing = torch.arange(200000, dtype=torch.float32)
        net = torch.nn.Module()
        for name, t in (("start", backing[:3]), ("middle", backing[100:106]), ("stride", backing[:40:3]),
                        ("end", backing[-1:]), ("empty", backing[7:7]), ("negative", torch.tensor(-0.)),
                        ("complex", torch.tensor([2 + 3j]).conj()), ("expanded", backing[3].expand(3, 5))):
            net.register_buffer(name, t)
        net.register_buffer("alias", net.middle)
        row = export_weights(net, self.path)
        self.assertLess(row["bytes"], backing.numel())
        state = torch.load(self.path, weights_only=True)
        for key, tensor in net.state_dict().items():
            actual = state[key]
            self.assertEqual(actual.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())
            self.assertTrue(torch.equal(actual, tensor))
        self.assertTrue(torch.signbit(state["negative"]))
        self.assertIs(state["alias"], state["middle"])

    def test_rejects_incomplete_or_nonfinite_state(self):
        for bad in (torch.nn.LazyLinear(5), torch.nn.Module()):
            with self.assertRaises(ValueError):
                export_weights(bad, self.path)
        for tensor in (torch.empty((1,), device="meta"), torch.zeros(2).to_sparse(),
                       torch.tensor(float("inf")), torch.tensor(float("nan")),
                       torch.tensor(complex(1., float("-inf")))):
            model = torch.nn.Module()
            model.register_buffer("bad", tensor)
            with self.assertRaises(ValueError):
                export_weights(model, self.path)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_rejects_extra_state_and_unsafe_metadata_before_save(self):
        class WithExtraState(torch.nn.Linear):
            def get_extra_state(self):
                return {"private": "omitted"}

        model = torch.nn.Linear(2, 3)
        state = model.state_dict()
        state._metadata[""]["payload"] = object()
        with patch.object(torch, "save") as save:
            with self.assertRaises(ValueError):
                export_weights(WithExtraState(2, 3), self.path)
            with patch.object(model, "state_dict", return_value=state), self.assertRaises(ValueError):
                export_weights(model, self.path)
            save.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_modified_reload_aborts_before_publication(self):
        model = torch.nn.Linear(3, 2)
        for edit in ("name", "dtype", "shape", "value", "metadata"):
            saved = model.state_dict()
            if edit == "name":
                del saved["bias"]
            if edit == "dtype":
                saved["bias"] = saved["bias"].double()
            if edit == "shape":
                saved["bias"] = saved["bias"].view(-1, 1)
            if edit == "value":
                saved["bias"] = saved["bias"] + 1
            if edit == "metadata":
                saved._metadata[""]["version"] = 100
            with self.subTest(edit=edit), patch.object(torch, "load", return_value=saved) as load:
                with self.assertRaises(ValueError):
                    export_weights(model, self.path)
                self.assertTrue(load.call_args.kwargs["weights_only"])
                self.assertEqual(load.call_args.kwargs["map_location"], "cpu")
                self.assertEqual(list(self.root.iterdir()), [])

    def test_failure_cleans_staging(self):
        for module, name in ((torch, "save"), (os, "fsync"), (torch, "load"), (os, "link")):
            with self.subTest(name=name), patch.object(module, name, side_effect=OSError):
                with self.assertRaises(OSError):
                    export_weights(torch.nn.Linear(3, 2), self.path)
                self.assertEqual(list(self.root.iterdir()), [])

    def test_does_not_replace_existing_file_or_broken_symlink(self):
        model = torch.nn.Linear(3, 2)
        self.path.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            export_weights(model, self.path)
        self.assertEqual(self.path.read_bytes(), b"keep")
        link = self.root / "alias.pt"
        try:
            link.symlink_to(self.root / "missing")
        except OSError:
            return  # Windows may deny creation of symlinks for this account.
        with self.assertRaises(FileExistsError):
            export_weights(model, link)
        self.assertTrue(link.is_symlink())
        self.assertFalse((self.root / "missing").exists())

    def test_only_one_concurrent_writer_publishes(self):
        barrier = Barrier(2)
        link = os.link

        def publish(src, dst):
            barrier.wait(timeout=10)
            link(src, dst)

        def save(model):
            try:
                return export_weights(model, self.path)
            except FileExistsError:
                return None

        models = [torch.nn.Linear(3, 2) for _ in range(2)]
        with patch.object(os, "link", side_effect=publish), ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(save, models))
        self.assertEqual(rows.count(None), 1)
        winner = next(i for i in range(2) if rows[i])
        self.assertEqual(rows[winner]["sha256"], sha256(self.path.read_bytes()).hexdigest())
        self.assertTrue(torch.equal(models[winner].weight, torch.load(self.path, weights_only=True)["weight"]))
        self.assertEqual(list(self.root.iterdir()), [self.path])
