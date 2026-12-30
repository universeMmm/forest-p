"""Check series timing, quality and process isolation offline with synthetic receipts."""
import unittest

from benchmarks import compare_local_series as series


def _row(name, seed, mode, first, control):
    token = name == "masked_gpt"
    device = mode if mode in series.DEVICES else "mps" if mode == "default" else "cpu"
    manual = mode in series.DEVICES
    scope = (0 if first else 1) + 2 * series.MODELS.index(name)
    elapsed = .25 if device == "mps" else .125
    actual = dict(elapsed_seconds=elapsed, training_seconds=.0625, steps=4)
    s = dict(roster=[dict(device=d) for d in series.DEVICES], selected_ranks=[series.DEVICES.index(device)],
             action="direct", plan=dict(completed_candidates=0), source="manual" if manual else "budget",
             calibration_seconds=.01, cache_written=False, candidates=[],
             explanation=dict(actual=actual, execution=dict(mode="inline")))
    if mode == "history" or control:
        s.update(history_key=f"{scope:064x}",
                 history_write=dict(status="recorded", reason="committed", full_calibration=False))
    if mode == "history":
        observations = [dict(ranks=[rank], runs=2 if first else 4, failures=0, median_seconds=duration)
                        for rank, duration in enumerate((.25, .125))]
        s.update(history=dict(observations=observations))
        detail = dict(requested="interval", default_ranks=[0], selected_ranks=[1], controls=[
            dict(o, min_seconds=o["median_seconds"], max_seconds=o["median_seconds"],
                 last_seconds=[o["median_seconds"]]*2) for o in observations])
        s["plan"].update(budget_seconds=0, local_fallback=detail)
    metrics = dict(quality_ok=True, steps=4, optimizer_steps=4, normalization="tokens" if token else "samples",
                   max_scheduler_difference=None, validation=.5, losses=[1., .9, .7, .6],
                   token_counts=[32, 31, 30, 29] if token else [None]*4, **dict.fromkeys(series.DIFFS, 0.))
    return dict(seed=seed, resumed_from_step=0, devices=[device], steps=4, optimizer_steps=4, selection=s,
                run_seconds=.3, check_seconds=.02, valid_tokens=122 if token else None, metrics=metrics)


def _sample():
    data = dict(protocol=series.PROTOCOL, sources=series._sources(), trainer_version="demo", torch="t",
                transformers="v", preparation=dict(wall_s=2., receipt=dict(seconds=1., files=5, bytes=12)),
                cases=[], passed=True)
    for name, phase, seeds, order in series._schedule():
        runs = {}
        for arm in order:
            strategy, mode = arm.split("_")
            groups = [[s] for s in seeds] if strategy == "fresh" else [seeds]
            runs[arm] = [
                dict(interpreter_s=.1, imports_s=.5, wall_s=2. if len(group) == 3 else 1.,
                     series_s=.31*len(group), installed=True, package="demo", recipe=name, threads=1,
                     rows=[_row(name, seed, mode, i == 0, phase == "control") for i, seed in enumerate(group)])
                for group in groups]
        data["cases"].append(dict(recipe=name, phase=phase, seeds=seeds, order=order, runs=runs))
    data["summary"] = series._summary(data)
    return data


class SeriesReportTests(unittest.TestCase):
    def test_shared_paired_costs_and_paid_controls(self):
        summary = series.check(_sample())["summary"]
        self.assertEqual(summary["jobs"], 120)
        self.assertAlmostEqual(summary["shared_saving_percent"]["history"]["median"], 100/3)
        self.assertEqual(summary["vs_best_shared_percent"]["default"]["worst"], 0.)
        self.assertEqual(summary["manual_collection_seconds"]["forecast"], 8.)

    def test_requires_complete_held_out_batches_and_precise_prices(self):
        for defect in ("controls", "reused", "timing", "seeds", "separation", "source", "metrics", "phases",
                       "steps", "counts", "before", "order", "numbers", "total"):
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                data = _sample()
                group = data["cases"][-1]
                runs = group["runs"]
                proc = runs["shared_history"][0]
                row = proc["rows"][1]
                s = row["selection"]
                if defect == "controls":
                    s["history"]["observations"][1]["runs"] = 3
                elif defect == "reused":
                    runs["fresh_cpu"].pop()
                elif defect == "timing":
                    proc["imports_s"] = 3.
                elif defect == "seeds":
                    row["seed"] += 1
                elif defect == "separation":
                    s["history_key"] = proc["rows"][0]["selection"]["history_key"]
                elif defect == "source":
                    s["plan"]["local_fallback"]["controls"][0]["min_seconds"] = .06
                elif defect == "metrics":
                    row["metrics"]["quality_ok"] = False
                elif defect == "phases":
                    row["check_seconds"] = .15
                elif defect == "steps":
                    row["resumed_from_step"] = 2
                elif defect == "counts":
                    row["metrics"]["token_counts"].reverse()
                elif defect == "before":
                    data["preparation"]["wall_s"] = .01
                elif defect == "order":
                    group["order"].reverse()
                elif defect == "numbers":
                    row["metrics"]["validation"] = float("nan")
                elif defect == "total":
                    data["summary"]["jobs"] -= 1
                series.check(data)
