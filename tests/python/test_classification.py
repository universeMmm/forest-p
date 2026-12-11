import unittest

from benchmarks._test_support import setUpModule, torch
from forest_p import backend_info, select_device

if torch is not None:
    from benchmarks.classification import dataset, run


class ClassifierTests(unittest.TestCase):
    def compare(self, name):
        device = select_device(name)
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        x, y = dataset(17)
        for model in ("linear", "mlp"):
            with self.subTest(device=name, model=model):
                result = run(model, x, y, device=device, seed=17, epochs=6)
                baseline, candidate = result["runs"]["off"], result["runs"]["on"]
                self.assertEqual(candidate["backend"], "pytorch" if model == "linear"
                                 else backend_info(device)["implementation"])
                self.assertAlmostEqual(baseline["initial_loss"], candidate["initial_loss"], delta=1e-5)
                self.assertLess(candidate["train"]["loss"], candidate["initial_loss"])
                self.assertGreater(candidate["validation"]["accuracy"], 0.75)
                self.assertAlmostEqual(baseline["validation"]["accuracy"], candidate["validation"]["accuracy"],
                                       delta=0.01)
                self.assertLess(result["relative_update_error"], 0.01)

    def test_cpu(self):
        self.compare("cpu")

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
    def test_mps(self):
        self.compare("mps")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires NVIDIA CUDA")
    def test_cuda(self):
        self.compare("cuda")
