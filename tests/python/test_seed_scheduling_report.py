"""Replay synthetic schedule receipts without importing PyTorch or running workers."""
import unittest

from benchmarks.compare_seed_scheduling import _check_run


ARMS = ("series-cpu", "parallel", "joint", "joint-shared")
SEEDS = [81, 97]


def _row(seed, devices):
    pair = len(devices) == 2
    splits = [[4, 3], [3, 4], [4, 3], [3, 4]] if pair else [[7] for _ in range(4)]
    metrics = dict(quality_ok=True, steps=4, optimizer_steps=4, normalization="samples",
                   max_loss_difference=0., validation_difference=1.e-7, max_state_difference=0.,
                   max_optimizer_difference=0., max_scheduler_difference=None, validation=.4,
                   losses=[.9, .7, .6, .5], token_counts=[None] * 4, allocations=splits)
    row = dict(quality_ok=True, seed=seed, devices=devices, steps=4, optimizer_steps=4,
               valid_tokens=None, metrics=metrics)
    if not pair:
        roster = [dict(rank=i, node=0, device=d) for i, d in enumerate(("mps", "cpu"))]
        actual = dict(training_seconds=.125, elapsed_seconds=.25, steps=4)
        decision = dict(source="manual", action="direct", cache_written=False, candidates=[],
                        plan=dict(completed_candidates=0), calibration_seconds=.01, roster=roster,
                        selected_ranks=[int(devices == ["cpu"])],
                        explanation=dict(actual=actual, execution=dict(mode="inline")))
        row.update(selection=decision, resumed_from_step=0, run_seconds=.375, check_seconds=.0625)
    return row


def _item(arm):
    data = dict(recipe="forecast", mode=arm, seeds=list(SEEDS), threads=1, trainer_version="demo",
                installed=True, confirmation=None, plan=None, report=None, joint_shared=None)
    item = dict(wall_s=3., data=data)
    if arm == "joint-shared":
        data["joint_shared"] = dict(rows=[_row(s, ["mps", "cpu"]) for s in SEEDS], makespan_seconds=2.)
        return item
    serial = arm == "series-cpu"
    tasks = []
    for i, name in enumerate(("a", "b")):
        devices = ["mps", "cpu"] if arm == "joint" else ["mps" if arm == "parallel" and not i else "cpu"]
        start = .125 + i * (.25 if arm == "parallel" else 1.)
        timing = dict(start_seconds=start, end_seconds=start + .75)
        attempt = dict(attempt=1, quality_ok=True, failure=None, error_type=None,
                       elapsed_seconds=.75, result=_row(SEEDS[i], devices), **timing)
        tasks.append(dict(task=name, resources=sorted(devices), quality_ok=True, retries=0,
                          attempts=[attempt], **timing))
    report = dict(selected="series" if serial else "assigned", quality_ok=True, retries=0,
                  failed_attempts=0, failed_tasks=[], tasks=tasks, makespan_seconds=2.,
                  history=dict(status="recorded", batches=2 if arm == "joint" else 1))
    if serial:
        report["series"] = dict(startup_seconds=.125, cleanup_seconds=.125, failure=None, error_type=None)
    data["report"] = report
    return item


def _result(item, index=0):
    data = item["data"]
    if data["joint_shared"]:
        return data["joint_shared"]["rows"][index]
    return data["report"]["tasks"][index]["attempts"][0]["result"]


def _check(item, arm):
    return _check_run(item, "forecast", SEEDS, arm, "demo")


class SeedSchedulingReportTests(unittest.TestCase):
    def test_complete_results_in_requested_seed_order(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                item = _item(arm)
                self.assertEqual(_check(item, arm), [_result(item, i) for i in range(2)])

    def test_process_identity_and_declared_seeds(self):
        for field, value in (("installed", False), ("trainer_version", "old"), ("threads", 2),
                             ("recipe", "masked_gpt"), ("mode", "parallel"), ("seeds", SEEDS[::-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                item = _item("series-cpu")
                item["data"][field] = value
                _check(item, "series-cpu")

    def test_repeated_seed_and_failed_reference_checks(self):
        for arm in ARMS:
            for change in (dict(quality_ok=False), dict(validation=float("nan")),
                           dict(max_optimizer_difference=.002), dict(token_counts=[1] * 4)):
                with self.subTest(arm=arm, change=change), self.assertRaises(ValueError):
                    item = _item(arm)
                    _result(item, 1)["metrics"].update(change)
                    _check(item, arm)
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                item = _item(arm)
                _result(item, 1)["seed"] = SEEDS[0]
                _check(item, arm)

    def test_device_and_batch_assignments(self):
        for arm in ARMS:
            with self.subTest(arm=arm, change="devices"), self.assertRaises(ValueError):
                item = _item(arm)
                _result(item)["devices"] = ["cpu"] if arm != "series-cpu" else ["mps"]
                _check(item, arm)
            with self.subTest(arm=arm, change="allocations"), self.assertRaises(ValueError):
                item = _item(arm)
                _result(item)["metrics"]["allocations"][2][0] += 1
                _check(item, arm)

    def test_overlap_is_required_only_for_parallel(self):
        for arm, start in (("parallel", .875), ("series-cpu", .625), ("joint", .625)):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                item = _item(arm)
                second = item["data"]["report"]["tasks"][1]
                for part in (second, second["attempts"][0]):
                    part.update(start_seconds=start, end_seconds=start + .75)
                if arm == "series-cpu":
                    item["data"]["report"]["series"]["cleanup_seconds"] = 2. - (start + .75)
                _check(item, arm)

    def test_claimed_parallel_window_must_match_the_attempt(self):
        item = _item("parallel")
        # Keep the task envelope but move its actual execution after the first one.
        attempt = item["data"]["report"]["tasks"][1]["attempts"][0]
        attempt.update(start_seconds=1., end_seconds=1.75)
        with self.assertRaises(ValueError):
            _check(item, "parallel")

    def test_wall_time_and_nested_clocks(self):
        for arm in ARMS:
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                item = _item(arm)
                item["wall_s"] = 1.
                _check(item, arm)
        with self.assertRaises(ValueError):
            item = _item("series-cpu")
            _result(item)["check_seconds"] = .5
            _check(item, "series-cpu")
        with self.assertRaises(ValueError):
            item = _item("joint")
            item["data"]["report"]["tasks"][0]["attempts"][0]["elapsed_seconds"] = .01
            _check(item, "joint")

    def test_failed_tasks_and_wrong_history_batches(self):
        for arm in ("series-cpu", "parallel", "joint"):
            with self.subTest(arm=arm, change="receipt"), self.assertRaises(ValueError):
                item = _item(arm)
                item["data"]["report"]["history"]["batches"] = 3
                _check(item, arm)
            with self.subTest(arm=arm, change="attempt"), self.assertRaises(ValueError):
                item = _item(arm)
                item["data"]["report"]["tasks"][1]["attempts"][0]["quality_ok"] = False
                _check(item, arm)
