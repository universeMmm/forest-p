"""Check two-width trial admissions, independent histories and matched command times offline."""
from copy import deepcopy
from math import fsum
from pathlib import Path
from statistics import median
import unittest

from benchmarks import check_robust_probe as check


AUTO = ("zero", "optimistic", "robust")
ARMS = ("single", "joint", *AUTO)


class RobustProbeStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = check._load(Path(check.__file__).with_name("robust-probe-m5.json"))
        cls.report = check.replay(cls.data)

    def groups(self):
        for model, start in (("tiny", 0), ("wide", 4)):
            cases = self.data["cases"][start:start + 4]
            yield self.report["workloads"][model], [cases[0]["runs"]["collect"], cases[1]["runs"]["confirm"]], cases[2:]

    def test_matched_workloads_and_validation(self):
        report = self.report
        self.assertTrue(report["complete"])
        self.assertEqual((report["training_runs"], report["comparison_groups"]), (24, 4))
        self.assertEqual(report["preparation_s"], self.data["preparation"]["wall_s"])
        self.assertEqual(set(report["workloads"]), {"tiny", "wide"})
        for group, prior, cases in self.groups():
            tiny = group["model"] == "tiny"
            self.assertEqual([r["steps"] for r in prior], [64 if tiny else 32] * 2)
            self.assertEqual(cases[0]["order"], list(ARMS if tiny else ARMS[::-1]))
            self.assertEqual(cases[1]["order"], cases[0]["order"][::-1])
            for case, item in zip(cases, group["comparisons"], strict=True):
                self.assertEqual(case["workload_config"]["width"], 256 if tiny else 640)
                self.assertEqual((item["seed"], item["steps"]), (case["seed"], 640 if tiny else 128))
                rows = case["runs"]
                losses = [r["validation"]["loss"] for r in rows.values()]
                self.assertEqual(item["validation_difference"], max(losses) - min(losses))
                self.assertLessEqual(item["validation_difference"], self.data["tolerance"])
                best = min(("single", "joint"), key=lambda k: rows[k]["wall_s"])
                self.assertEqual(item["best_manual"], best)
                gain = rows["single"]["wall_s"] - rows["joint"]["wall_s"]
                self.assertEqual(item["manual_joint_saving_s"], gain)
                self.assertEqual(item["forecast_minus_manual_saving_s"],
                                 group["forecast"]["median_joint_saving_s"] - gain)
                for name in AUTO:
                    run = item["runs"][name]
                    self.assertEqual(run["saved_vs_zero_s"], rows["zero"]["wall_s"] - rows[name]["wall_s"])
                    self.assertAlmostEqual(run["gap_percent"], 100 * (rows[name]["wall_s"] / rows[best]["wall_s"] - 1))

    def test_first_forecasts_use_only_the_two_short_calibrations(self):
        for group, prior, cases in self.groups():
            forecast = group["forecast"]
            steps = cases[0]["steps"]
            self.assertEqual(forecast["prior_seeds"], [cases[0]["seed"] - 10, cases[0]["seed"] - 9])
            for row, trial in zip(prior, forecast["trials"], strict=True):
                base, joint = row["device_selection"]["candidates"]
                for profile, key in ((base, "single_s"), (joint, "joint_s")):
                    first, *warm = profile["step_seconds"]
                    self.assertAlmostEqual(trial[key], profile["setup_seconds"] + first + (steps - 1) * median(warm))
                self.assertEqual(trial["joint_saving_s"], trial["single_s"] - trial["joint_s"])
                self.assertEqual(trial["required_s"], max(trial["minimum_gain_s"], trial["noise_s"]))
                self.assertEqual(trial["above_threshold_s"] > 0, trial["selected"] == [0, 1])
            gains = [t["joint_saving_s"] for t in forecast["trials"]]
            wins = sum(t["selected"] == [0, 1] for t in forecast["trials"])
            self.assertEqual(forecast["joint_wins"], wins)
            self.assertEqual(forecast["median_joint_saving_s"], median(gains))
            vote = forecast["hypothetical_profile_vote"]
            self.assertEqual(vote["evidence"]["source_steps"], [r["steps"] for r in prior])
            self.assertEqual(vote["evidence"]["trial_winners"], [t["selected"] for t in forecast["trials"]])
            self.assertEqual(vote["selected_ranks"] is not None, vote["evidence"]["reason"] == "accepted")
            robust = forecast["plans"]["robust"]
            self.assertAlmostEqual(robust["cost_s"], max(r["selection_s"] for r in prior))
            self.assertAlmostEqual(robust["saving_per_run_s"], min(gains) if wins == 2 else 0.)
            for name in ("optimistic", "robust"):
                plan = cases[0]["runs"][name]["device_selection"]["plan"]
                expected = forecast["plans"][name]
                self.assertEqual(expected["cost_s"], plan["probe_cost_seconds"])
                self.assertEqual(expected["saving_per_run_s"], plan["saving_per_run_seconds"])
                net = expected["saving_per_run_s"] * group["expected_runs"] - expected["cost_s"]
                self.assertAlmostEqual(expected["net_s"], net)

    def test_independent_tiny_jobs_and_sequential_wide_jobs(self):
        for group, prior, cases in self.groups():
            jobs = 1 if group["model"] == "tiny" else 2
            self.assertEqual(group["expected_runs"], jobs)
            for i, (case, item) in enumerate(zip(cases, group["comparisons"], strict=True)):
                index = i % jobs
                for name in AUTO:
                    run, source = item["runs"][name], case["runs"][name]
                    stored = source["stored"]
                    previous = cases[0]["runs"][name] if index else prior[-1] if name != "zero" else None
                    self.assertEqual(source["snapshot"]["history_sha256"], previous and previous["history_sha256"])
                    self.assertEqual(source["snapshot"]["rows"], (0 if name == "zero" else 2) + index)
                    self.assertEqual(run["expected_runs"], jobs - index)
                    self.assertEqual(run["selected_forecast_s"], stored["predicted_s"])
                    self.assertEqual(run["selected_elapsed_s"], stored["elapsed_s"])
                    if stored["predicted_s"] is None:
                        self.assertIsNone(run["error_s"])
                    else:
                        self.assertAlmostEqual(run["error_s"], stored["elapsed_s"] - stored["predicted_s"])
                if not index:
                    credit, = item["runs"]["robust"]["credits"]
                    for key in ("candidate_error", "fallback_error"):
                        self.assertEqual(credit[key], dict(runs=0, median_error_seconds=None, penalty_seconds=0.))

    def test_accounting_keeps_prior_costs_separate(self):
        for group, prior, cases in self.groups():
            totals = group["accounting"]
            self.assertEqual(totals["prior_wall_s"], fsum(r["wall_s"] for r in prior))
            self.assertEqual(totals["prior_selection_s"], fsum(r["selection_s"] for r in prior))
            times = {k: fsum(c["runs"][k]["wall_s"] for c in cases) for k in ARMS}
            self.assertEqual(totals["total_s"], times)
            for name in AUTO:
                gaps = [item["runs"][name]["gap_percent"] for item in group["comparisons"]]
                self.assertEqual(totals["manual_gap_percent"][name], dict(median=median(gaps), worst=max(gaps)))
            for ref, name in (("zero", "optimistic"), ("zero", "robust"), ("optimistic", "robust")):
                result = totals["against_zero"][name] if ref == "zero" else totals["robust_vs_default"]
                self.assertAlmostEqual(result["total_saving_seconds"], times[ref] - times[name])
                self.assertEqual(result["candidate"]["selection_seconds"],
                                 fsum(c["runs"][name]["selection_s"] for c in cases))
                if ref == "zero":
                    charged = totals["including_prior_vs_zero"][name]
                    self.assertEqual(charged["candidate"]["setup_seconds"], totals["prior_wall_s"])
                    self.assertAlmostEqual(charged["total_saving_seconds"],
                                           result["total_saving_seconds"] - totals["prior_wall_s"])
                self.assertEqual([p["job_id"] for p in result["trajectory"]], [str(c["seed"]) for c in cases])
                for i, point in enumerate(result["trajectory"], 1):
                    saved = fsum(c["runs"][ref]["wall_s"] - c["runs"][name]["wall_s"] for c in cases[:i])
                    self.assertAlmostEqual(point["cumulative_saving_seconds"], saved)

    def test_short_summary_matches_each_verified_pair(self):
        summary = check._summary(self.report)
        for group, prior, cases in self.groups():
            for case in cases:
                line, = (line for line in summary.splitlines() if line.startswith(str(case["seed"])))
                values = line.split()[1:6]
                self.assertEqual(values, [format(case["runs"][key]["wall_s"], ".3f") for key in ARMS])
            spent = fsum(r["wall_s"] for r in prior)
            for name in ("optimistic", "robust"):
                saved = fsum(c["runs"]["zero"]["wall_s"] - c["runs"][name]["wall_s"] for c in cases)
                self.assertIn(f"saved {saved:+.3f} s   including prior {saved - spent:+.3f} s", summary)

    def reject(self, **changes):
        for name, change in changes.items():
            with self.subTest(change=name):
                data = deepcopy(self.data)
                change(data["cases"])
                with self.assertRaises(ValueError):
                    check.replay(data)

    def test_reject_changes_to_workload_or_quality(self):
        def change_loss(cases):
            rows = cases[2]["runs"]
            row = rows["robust"]
            loss = rows["single"]["loss"] + 2 * self.data["tolerance"]
            row.update(loss=loss, loss_delta=abs(loss - rows["single"]["loss"]))
            row["validation"]["loss"] = loss

        self.reject(
            incomplete=lambda c: c.pop(),
            reordered=lambda c: c[3]["order"].reverse(),
            missing_arm=lambda c: c[7]["runs"].pop("joint"),
            width=lambda c: c[4]["workload_config"].update(width=256),
            duplicate_input=lambda c: c[6]["fixture"].update(train=c[2]["fixture"]["train"]),
            validation=lambda c: c[3]["fixture"].update(valid="0" * 64),
            reports=lambda c: c[7]["runs"]["joint"].update(report_sha256=c[2]["runs"]["joint"]["report_sha256"]),
            updates=lambda c: c[2]["runs"]["single"].update(optimizer_steps=1),
            quality=change_loss,
            tokens=lambda c: c[6]["runs"]["robust"].update(tokens=1),
        )

    def test_reject_changes_to_history_and_cost_evidence(self):
        def repeated_history(cases):
            first = cases[0]["runs"]["collect"]
            second = cases[1]["runs"]["confirm"]
            first["history_sha256"] = second["snapshot"]["history_sha256"] = second["history_sha256"]

        def false_error(cases):
            plan = cases[2]["runs"]["robust"]["device_selection"]["plan"]
            plan["cost_prior"]["robust_savings"][0]["candidate_error"]["runs"] = 1

        self.reject(
            repeated_history=repeated_history,
            future_error=false_error,
            forecast=lambda c: c[0]["runs"]["collect"]["stored"].update(predicted_s=None),
            stale_history=lambda c: c[7]["runs"]["robust"]["snapshot"].update(rows=2),
            wrong_cache=lambda c: c[7]["runs"]["optimistic"]["snapshot"].update(cache_sha256="0" * 64),
            mixed_histories=lambda c: c[3]["runs"]["zero"]["snapshot"].update(
                history_sha256=c[2]["runs"]["zero"]["history_sha256"]),
            preview=lambda c: c[1]["runs"]["confirm"].update(previews=[{"wall_s": 1.}]),
            wrong_horizon=lambda c: c[7]["runs"]["robust"]["device_selection"]["plan"].update(expected_runs=2),
            discounted_cost=lambda c: c[6]["runs"]["robust"]["device_selection"]["plan"].update(probe_cost_seconds=0.),
            missing_trial=lambda c: c[4]["runs"]["collect"]["trial_traces"].pop(),
            duration=lambda c: c[6]["runs"]["optimistic"]["stored"].update(elapsed_s=0.),
            clock=lambda c: c[3]["runs"]["joint"].update(wall_s=0.),
        )


if __name__ == "__main__":
    unittest.main()
