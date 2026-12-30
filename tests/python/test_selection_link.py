"""Device selection link probes use synthetic data and a single clock."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from benchmarks._test_support import _ThreadStore, local_test_store, torch
from forest_p import _selection_link as link


def run_hosts(scope, count):
    with ThreadPoolExecutor(count) as pool:
        calls = [pool.submit(link.observe, scope, i, count) for i in range(count)]
        return [call.result() for call in calls]


class SelectionLinkTests(unittest.TestCase):
    def test_directions_medians_and_cleanup(self):
        store = _ThreadStore(2)
        # A slow warmup and one outlier in each phase must not dominate.
        milliseconds = [104, 1, 3, 6, 101, 99, 98, 2, 4, 7]
        ticks = [t for i, ms in enumerate(milliseconds)
                 for t in (i * 200_000_000, i * 200_000_000 + ms * 1_000_000)]
        with patch.object(link, "perf_counter_ns", side_effect=ticks), patch.object(store, "set", wraps=store.set) as put:
            report, other = run_hosts(store, 2)
        self.assertIsNone(other)
        self.assertEqual(store.num_keys(), 0)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        row, = report["peers"]
        self.assertEqual(row["node_rank"], 1)
        self.assertAlmostEqual(row["latency_seconds"], .002)
        self.assertAlmostEqual(row["upload_seconds"], .004)
        self.assertAlmostEqual(row["download_seconds"], .007)
        self.assertEqual(report["payload_bytes"], 65536)
        for direction in ("request", "response"):
            lengths = [len(call.args[1]) for call in put.call_args_list if call.args[0].endswith(direction)]
            self.assertEqual(len(lengths), 10)
            self.assertEqual(lengths.count(65536), 3)
            self.assertEqual(lengths.count(1), 7)

    @unittest.skipUnless(torch is not None and hasattr(torch.distributed, "HashStore"), "requires HashStore")
    def test_three_hosts_use_only_the_supplied_namespace(self):
        raw = local_test_store(timeout=3)
        raw.set("selection/link/1/0/request", b"unrelated")
        scope = torch.distributed.PrefixStore("job", raw)
        report, second, third = run_hosts(scope, 3)
        self.assertIsNone(second)
        self.assertIsNone(third)
        self.assertEqual([row["node_rank"] for row in report["peers"]], [1, 2])
        self.assertFalse(link.changed(report, json.loads(json.dumps(report))))
        self.assertEqual(raw.num_keys(), 1)
        self.assertEqual(raw.get("selection/link/1/0/request"), b"unrelated")

    def test_single_host_has_no_store_traffic_and_invalid_indices_fail(self):
        report = link.observe(None, 0, 1)
        self.assertEqual(report["peers"], [])
        self.assertFalse(link.changed(report, report))
        for node, count in ((-1, 1), (1, 1), (True, 2), (0, False), (0, 0)):
            with self.subTest(node=node, count=count), self.assertRaises(ValueError):
                link.observe(None, node, count)

    def test_missing_or_bad_peer_does_not_yield_a_measurement(self):
        for node in (0, 1):
            with self.subTest(node=node), self.assertRaises(TimeoutError):
                link.observe(_ThreadStore(.01), node, 2)
        store = _ThreadStore(1)
        store.set("selection/link/1/0/response", b"invalid")
        with self.assertRaisesRegex(RuntimeError, "response"):
            link.observe(store, 0, 2)

    def test_changes_must_exceed_absolute_and_relative_thresholds(self):
        original, *_ = run_hosts(_ThreadStore(2), 3)
        for metric in ("latency_seconds", "upload_seconds", "download_seconds"):
            for before, after, expected in ((1e-6, 86e-6, False), (.005, .008, False), (.003, .007, True)):
                prior, latest = deepcopy(original), deepcopy(original)
                prior["peers"][1][metric] = before
                latest["peers"][1][metric] = after
                self.assertEqual(link.changed(prior, latest), expected)
                self.assertEqual(link.changed(latest, prior), expected)

    def test_incomplete_corrupt_and_different_topologies_expire(self):
        valid, _ = run_hosts(_ThreadStore(2), 2)
        peer, = valid["peers"]
        invalid = [None, [], {}, link.observe(None, 0, 1), valid | {"peers": []},
                   valid | {"rounds": 1}, valid | {"payload_bytes": 256}, valid | {"schema": True},
                   valid | {"peers": [peer | {"node_rank": 2}]}]
        for value in (0, None, -2, True, "1", float("inf"), float("nan")):
            invalid.append(valid | {"peers": [peer | {"upload_seconds": value}]})
        for record in invalid:
            with self.subTest(record=record):
                self.assertTrue(link.changed(record, valid))
                self.assertTrue(link.changed(valid, record))
