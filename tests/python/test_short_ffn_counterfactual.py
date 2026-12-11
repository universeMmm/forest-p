"""The archived-update ablation changes only the FFN and keeps its checkpoint pristine."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from benchmarks._matched_routes import digest
from benchmarks._test_support import setUpModule, torch
from benchmarks.short_ffn_counterfactual import make_plan, restore


class ShortFFNCounterfactualTests(unittest.TestCase):
    def test_only_switch_target_visits_change_after_the_first_actual_use(self):
        widths = [48, 32, 48, 32, 48, 32]
        rows = [dict(calls=[["residual_rms_norm", i % 2 == 0], ["gelu_mlp", False]] * 2,
                     timing=[[0, "sync"], ["after_step", "event"]]) for i in range(len(widths))]
        original = deepcopy(rows)
        archive = dict(arm="capture", layers=2, steps=len(rows), matched=dict(
            steps=rows, route_sha256=digest([r["calls"] for r in rows]),
            timing_sha256=digest([r["timing"] for r in rows])))
        native, fused, visits = make_plan(archive, dict(steps=[dict(sequence_length=s) for s in widths]),
                                          dict(physical_step=2, first_used_step=4, sequence_length=32))
        self.assertEqual(native, original)
        self.assertEqual(visits, [4, 6])
        for i, (baseline, alternate) in enumerate(zip(original, fused), 1):
            self.assertEqual(baseline["timing"], alternate["timing"])
            for (op, old), (name, new) in zip(baseline["calls"], alternate["calls"]):
                self.assertEqual(op, name)
                self.assertEqual(new, True if i in visits and op == "gelu_mlp" else old)

    def test_each_fork_starts_from_the_same_weights_and_adamw_moments(self):
        def session():
            model = torch.nn.Linear(3, 2)
            return SimpleNamespace(model=model, optimizer=torch.optim.AdamW(model.parameters()))

        def step(s):
            s.optimizer.zero_grad(set_to_none=True)
            s.model(torch.ones(2, 3)).square().mean().backward()
            s.optimizer.step()

        reference, fork = session(), session()
        step(reference)
        original = deepcopy(reference.model.state_dict())
        original_state = deepcopy(reference.optimizer.state_dict()["state"])
        for _ in range(2):
            restore(reference, fork)
            for k, value in fork.model.state_dict().items():
                self.assertTrue(torch.equal(original[k], value))
            for key, state in fork.optimizer.state_dict()["state"].items():
                for k, value in state.items():
                    self.assertTrue(torch.equal(original_state[key][k], value))
                    self.assertNotEqual(reference.optimizer.state_dict()["state"][key][k].data_ptr(),
                                        value.data_ptr())
            step(fork)
            self.assertFalse(torch.equal(fork.model.weight, reference.model.weight))
            for key, state in reference.optimizer.state_dict()["state"].items():
                self.assertTrue(all(torch.equal(original_state[key][k], v) for k, v in state.items()))
            self.assertTrue(all(torch.equal(original[k], v) for k, v in reference.model.state_dict().items()))
