"""Checks on report publication and the end-to-end comparison formulas."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from benchmarks import report
from benchmarks.hybrid_training import write_fixture
from benchmarks.report import paired, summarize


class ReportPublicationTests(unittest.TestCase):
    def test_only_one_concurrent_writer_publishes_a_new_report(self):
        ready = Barrier(2, timeout=5)

        def wait_before_publish(publish):
            def synchronized_publish(source, destination):
                ready.wait()
                return publish(source, destination)
            return synchronized_publish

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=2) as pool:
            path = Path(directory) / "report.json"

            def write(writer):
                try:
                    report.write_json_atomic(path, {"writer": writer}, overwrite=False)
                except FileExistsError:
                    return None
                return writer

            with patch.multiple(
                report.os,
                link=wait_before_publish(report.os.link),
                replace=wait_before_publish(report.os.replace),
            ):
                winners = [writer for writer in pool.map(write, (0, 1)) if writer is not None]

            self.assertEqual(len(winners), 1)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"writer": winners[0]})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_overwrite_replaces_previous_report_and_keeps_formatting(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            report.write_json_atomic(path, {"writer": 0})
            report.write_json_atomic(path, {"writer": 1}, trailing_newline=True, indent=2)
            self.assertEqual(path.read_text(encoding="utf-8"), '{\n  "writer": 1\n}\n')

    def test_incomplete_fixture_is_invisible_and_two_retries_cannot_clobber(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pt"

            def fail_after_writing(out):
                out.write(b"partial fixture")
                out.flush()
                self.assertFalse(path.exists())
                raise OSError("fixture write failed")

            with self.assertRaisesRegex(OSError, "fixture write failed"):
                write_fixture(path, fail_after_writing)
            self.assertEqual(list(path.parent.iterdir()), [])

            ready = Barrier(2, timeout=5)

            def retry(content):
                def serialize(out):
                    out.write(content)
                    ready.wait()

                try:
                    write_fixture(path, serialize)
                except FileExistsError:
                    return None
                return content

            with ThreadPoolExecutor(max_workers=2) as pool:
                winners = [value for value in pool.map(retry, (b"fixture A", b"fixture B")) if value is not None]
            self.assertEqual(len(winners), 1)
            self.assertEqual(path.read_bytes(), winners[0])
            self.assertEqual(list(path.parent.iterdir()), [path])
            control = path.with_name("direct.pt")
            control.write_bytes(b"")
            self.assertEqual(S_IMODE(path.stat().st_mode), S_IMODE(control.stat().st_mode))

    def test_existing_fixture_is_rejected_before_serialization(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pt"
            path.write_bytes(b"existing fixture")
            paths = [path]
            if os.name == "posix":
                dangling = path.with_name("dangling.pt")
                dangling.symlink_to("missing.pt")
                paths.append(dangling)

            def serialize(_out):
                self.fail("attempted to serialize an existing fixture")

            for destination in paths:
                with self.subTest(destination=destination.name), self.assertRaises(FileExistsError):
                    write_fixture(destination, serialize)
            self.assertEqual(path.read_bytes(), b"existing fixture")
            self.assertEqual(set(path.parent.iterdir()), set(paths))


class PairedResultTests(unittest.TestCase):
    def test_fixed_budget_report_survives_an_unreached_target(self):
        run = dict(engine="compile", seed=101, steady_tokens_s=100, target_s=None,
                   p50_step_ms=2, p95_step_ms=3, peak_allocated_bytes=None)
        off = dict(run, enabled=False, validation=[dict(loss=2.41)],
                   fixed_budget=dict(step=400, loss=2.65, seconds=100))
        on = dict(run, enabled=True, target_s=112, validation=[dict(loss=2.39)],
                  fixed_budget=dict(step=400, loss=2.64, seconds=80))
        summary = summarize([off, on])
        effect = summary["paired"]["compile"]
        self.assertIsNone(effect["time_saved"])
        self.assertEqual(effect["both_reached_quality"], [])
        self.assertAlmostEqual(effect["fixed_budget_time_saved"]["percent"], 20.)
        self.assertEqual(summary["absolute"]["compile_on"]["median_fixed_budget_s"], 80)
        self.assertEqual(summary["absolute"]["compile_off"]["median_fixed_budget_loss"], 2.65)
        on["fixed_budget"] = dict(on["fixed_budget"], step=425)
        with self.assertRaisesRegex(ValueError, "fixed training budget"):
            paired({101: off}, {101: on})

    def test_throughput_and_time_saved_have_different_denominators(self):
        off = {seed: {"steady_tokens_s": 100, "target_s": 50} for seed in (101, 102)}
        on = {seed: {"steady_tokens_s": 125, "target_s": 40} for seed in (101, 102)}
        result = paired(off, on)
        self.assertAlmostEqual(result["throughput_change"]["percent"], 25)
        self.assertAlmostEqual(result["time_saved"]["percent"], 20)
        self.assertAlmostEqual(result["time_saved"]["speedup_x"], 1.25)
        self.assertAlmostEqual(result["time_saved"]["median_seconds_saved"], 10)
        for bound in result["time_saved"]["ci95_percent"]:
            self.assertAlmostEqual(bound, 20)

    def test_unreached_quality_is_retained(self):
        off = {101: {"steady_tokens_s": 100, "target_s": 40}}
        on = {101: {"steady_tokens_s": 80, "target_s": None}}
        result = paired(off, on)
        self.assertAlmostEqual(result["throughput_change"]["percent"], -20)
        self.assertIsNone(result["throughput_change"]["ci95_percent"])
        self.assertIsNone(result["time_saved"])

    def test_unpaired_seeds_are_rejected(self):
        with self.assertRaises(ValueError):
            paired({101: {}}, {102: {}})
