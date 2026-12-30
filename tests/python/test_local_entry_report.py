"""Replay the local entry comparison without requiring torch or real devices."""
import unittest

from benchmarks import compare_local_entry as entry


def _example():
    cases = []
    for name, seed, order in entry._blocks():
        runs = {}
        for arm in order:
            device = "mps" if arm in ("mps", "default") else "cpu"
            tokens = name == "masked_gpt"
            losses = [1., .9, .8, .7]
            stages = []
            sources = (["manual", "checkpoint"] if arm.endswith("_resume") else [] if arm == "direct"
                       else [{"default": "budget", "probe": "measured"}.get(arm, "manual")])
            for i, source in enumerate(sources):
                n = 2 if len(sources) == 2 and i == 0 else 4
                rank = [entry.ROSTER.index(device)]
                probe = source == "measured"
                stages.append(dict(preview="pending" if probe else source, preview_ranks=None if probe else rank,
                                   ranks=rank, roster=entry.ROSTER, source=source, device=device, mode="inline",
                                   probes=2 if probe else 0, cursor=i*2, steps=n, updates=n-i*2, history=losses[:n],
                                   calibration_seconds=.02))
            check = dict(quality_ok=True, steps=4, optimizer_steps=4, normalization="tokens" if tokens else "samples",
                         max_scheduler_difference=None, **dict.fromkeys(entry.DIFFS, 1.e-7))
            runs[arm] = dict(arm=arm, recipe=name, seed=seed, installed=True, package="test", check=check,
                             setup_seconds=.4, run_seconds=.2, reference_seconds=.3,
                             wall_seconds={"default": 1.5, "probe": 2., "legacy_resume": 2.}.get(arm, 1.),
                             model_sha256="1"*64, optimizer_sha256="2"*64, devices=[device], losses=losses,
                             validation=.6, valid_tokens=[32, 31, 30, 29] if tokens else [None]*4, stages=stages)
        cases.append(dict(recipe=name, seed=seed, runs=runs, order=order))
    data = dict(cases=cases, sources=entry._sources(), protocol=entry.PROTOCOL,
                trainer_version="test", torch="test", transformers="test", passed=True)
    data["summary"] = entry._summary(data)
    return data


class EntryReplayTests(unittest.TestCase):
    def test_paired_metrics(self):
        d = entry.check(_example())
        gaps = d["summary"]["wall_gap_percent"]
        self.assertEqual(gaps["default_vs_best"]["median"], 50.)
        self.assertEqual(gaps["probe_vs_best"]["worst"], 100.)
        self.assertEqual(gaps["local_vs_legacy"]["median"], -50.)

    def test_resumed_state_and_probe_evidence(self):
        for arm, index, key, replacement in (
                ("local_resume", None, "optimizer_sha256", "a"*64), ("legacy_resume", None, "model_sha256", "b"*64),
                ("cpu", None, "losses", [1., .9, .8, .71]), ("mps", None, "validation", .9),
                ("default", None, "installed", False), ("cpu", None, "wall_seconds", .8),
                ("probe", None, "valid_tokens", [32, 31, 29, 30]),
                ("local_resume", 1, "cursor", 1), ("local_resume", 1, "source", "manual"),
                ("legacy_resume", 0, "history", [1., 2.]), ("probe", 0, "probes", 1),
                ("probe", 0, "preview", "manual"), ("default", 0, "probes", True),
                ("mps", 0, "ranks", [1]), ("cpu", 0, "calibration_seconds", float("nan"))):
            with self.subTest(arm=arm, field=key), self.assertRaises(ValueError):
                data = _example()
                r = data["cases"][-1]["runs"][arm]
                target = r if index is None else r["stages"][index]
                target[key] = replacement
                entry.check(data)

    def test_versions_sources_and_complete_pairs(self):
        for change in (lambda d: d["summary"].clear(), lambda d: d["sources"].clear(),
                       lambda d: d["cases"].pop(), lambda d: d["cases"][0]["order"].reverse(),
                       lambda d: d["cases"][0]["runs"]["probe"]["check"].update(quality_ok=False)):
            with self.assertRaises(ValueError):
                data = _example()
                change(data)
                entry.check(data)
