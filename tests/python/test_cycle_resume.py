"""Offline checks of the variable-length checkpoint receipt."""

from copy import deepcopy
import unittest

from benchmarks import check_cycle_resume as study


def case(model):
    seed, cycle, batch = study.CASES[model]

    def run(steps, offset):
        row = dict(devices=["cpu"], selection="checkpoint" if offset else "manual",
                   completed_candidates=0, resumed_from_step=offset, seed=seed, steps=steps, cursor=steps,
                   sequence_cycle=cycle.copy(), executed_steps=list(range(offset + 1, steps + 1)),
                   samples=[batch] * steps, step_losses=[1.] * steps, loss=1., validation=.9,
                   checkpoint_sha256="a" * 64, model_sha256="b" * 64, optimizer_sha256="c" * 64)
        if offset:
            row.update(selection_reason="resume_topology", probe_steps=0, completed_steps=steps-offset)
        if model == "gpt2":
            counts = [112, 240, 176, 368, 112, 240, 176][:steps]
            row.update(step_tokens=counts, valid_tokens=sum(counts), initial_loss=1.)
        return row

    before = ["d" * 64, "a" * 64]
    return dict(prefix=run(3, 0), resumed=run(7, 3), uninterrupted=run(7, 0),
                changed_cycle=dict(sequence_cycle=cycle[:-1] + [cycle[-1] + 1], error=study.REJECTION,
                                   before_sha256=before, after_sha256=before.copy()))


class CycleResume(unittest.TestCase):
    def test_incomplete_or_inconsistent_evidence_cannot_pass(self):
        good = dict(protocol=study.PROTOCOL, passed=True, resume_options=study.RESUME.copy(),
                    cases={model: case(model) for model in ("copy", "gpt2")})
        self.assertIs(study.check(good), good)
        for field, value in (("model_sha256", "e" * 64), ("optimizer_sha256", "f" * 64),
                             ("step_tokens", [112] * 7), ("valid_tokens", 1425), ("validation", .91),
                             ("probe_steps", 1), ("completed_candidates", 1), ("selection", "target"),
                             ("executed_steps", [1, 2, 3, 4]), ("resumed_from_step", 2)):
            broken = deepcopy(good)
            broken["cases"]["gpt2"]["resumed"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.check(broken)
        broken = deepcopy(good)
        broken["cases"]["copy"]["changed_cycle"]["after_sha256"].pop()
        with self.assertRaises(ValueError):
            study.check(broken)
