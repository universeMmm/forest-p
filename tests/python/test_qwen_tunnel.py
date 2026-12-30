"""Offline checks for Qwen rendezvous and Store measurements."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks import qwen_cluster
from benchmarks._payload_meter import PayloadMeter


class TunnelTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "train.txt").write_text("oak\nelm\n", encoding="utf-8")
        (self.root / "validation.txt").write_text("ash\n", encoding="utf-8")

    def parse(self, *options, mode="physical", rank=0):
        argv = ["--model-dir", str(self.root), "--mode", mode, "--output", str(self.root / "unused.json"),
                "--train", str(self.root / "train.txt"), "--validation", str(self.root / "validation.txt")]
        if mode != "single":
            argv.extend(["--devices", "mps", "cuda:0"])
        if mode in ("physical", "loopback"):
            argv.extend(["--node-rank", str(rank), "--master-port", "23456", "--prefix", "test"])
        if mode == "loopback":
            argv.append("--preflight")
        return qwen_cluster.parse_args([*argv, *options])

    def assert_rejected(self, *options, mode="physical"):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            self.parse(*options, mode=mode)
        self.assertEqual(error.exception.code, 2)

    def test_tunnel_uses_ipv4_loopback_on_both_ranks(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                args = self.parse("--ssh-tunnel", rank=rank)
                self.assertTrue(args.ssh_tunnel)
                self.assertEqual((args.master_addr, args.master_port), ("127.0.0.1", 23456))

    def test_tunnel_requires_physical_mode_and_excludes_master_addr(self):
        for mode in ("single", "local-pair", "loopback"):
            with self.subTest(mode=mode):
                self.assert_rejected("--ssh-tunnel", mode=mode)
        self.assert_rejected("--ssh-tunnel", "--master-addr", "192.0.2.1")

    def test_direct_and_rehearsal_rules_are_unchanged(self):
        self.assert_rejected()
        for address in ("127.0.0.1", "::1", "localhost", "0.0.0.0"):
            with self.subTest(address=address):
                self.assert_rejected("--master-addr", address)
        direct = self.parse("--master-addr", "192.0.2.1")
        self.assertFalse(direct.ssh_tunnel)
        self.assertEqual(direct.master_addr, "192.0.2.1")
        rehearsal = self.parse(mode="loopback")
        self.assertFalse(rehearsal.ssh_tunnel)
        self.assertEqual(rehearsal.master_addr, "127.0.0.1")

    def verify(self, tunnel_flags, hosts=("root", "helper"), mode="physical"):
        devices = ["mps", "cuda:0"]
        members, receipts = [], []
        for rank, (device, host, flag) in enumerate(zip(devices, hosts, tunnel_flags, strict=True)):
            worker = dict(rank=rank, node_rank=rank, device=device)
            members.append(SimpleNamespace(**worker, host=host))
            row = dict(**worker, host_sha256=qwen_cluster._digest(host))
            if flag is not None:
                row["ssh_tunnel"] = flag
            receipts.append(row)
        qwen_cluster._verify_start(receipts, mode, devices, members)

    def test_tunnel_agreement_with_legacy_direct_receipts(self):
        self.verify((True, True))
        self.verify((None, False))
        for flags in ((True, False), (False, True), (True, None)):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "SSH tunnel"):
                self.verify(flags)

    def test_tunnel_does_not_relax_host_identity(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), self.assertRaisesRegex(ValueError, "distinct OS"):
                self.verify((enabled, enabled), hosts=("root", "root"))
        self.verify((False, False), hosts=("root", "root"), mode="loopback")
        with self.assertRaisesRegex(ValueError, "same OS"):
            self.verify((False, False), mode="loopback")


class PayloadMeterTests(unittest.TestCase):
    def setUp(self):
        self.values = {
            "step/result": b"C" + (3).to_bytes(8, "little"),
            "step/result/0": b"abc",
            "step/result/1": b"de",
            "step/result/2": b"f",
            "step/ready": b"ok",
        }
        self.store = Mock()
        self.store.get.side_effect = self.values.__getitem__
        self.store.multi_get.side_effect = lambda keys: [self.values[key] for key in keys]
        clock_patch = patch("benchmarks._payload_meter.time")
        self.clock = clock_patch.start().perf_counter
        self.addCleanup(clock_patch.stop)

    def test_timed_transfers_count_each_request_once_without_begin_step(self):
        meter = PayloadMeter(self.store, time_values=True)
        self.clock.side_effect = [0, 1, 10, 12, 20, 24, 30, 38]
        self.assertIs(meter.set("step/rank1", b"ab"), self.store.set.return_value)
        meter.set("step/host2/0", b"cde")
        self.assertEqual(meter.get("step/result"), self.values["step/result"])
        keys = ["step/result/2", "step/result/0"]
        self.assertEqual(meter.multi_get(iter(keys)), [b"f", b"abc"])
        self.store.multi_get.assert_called_once_with(keys)
        self.assertEqual(meter.bytes, {"gradient_upload": 5, "weights_download": 13})
        self.assertEqual(meter.seconds, {"gradient_upload": 3, "weights_download": 12})

    def test_control_operations_do_not_contribute_to_transfer_time(self):
        meter = PayloadMeter(self.store, time_values=True)
        meter.set("step/ready", b"ok")
        meter.set("step/result", b"root sends weights")
        self.assertEqual(meter.get("step/ready"), b"ok")
        self.assertEqual(meter.multi_get(["step/ready"]), [b"ok"])
        self.assertEqual(meter.multi_get([]), [])
        self.assertFalse(meter.bytes)
        self.assertEqual(meter.multi_get(["step/ready", "step/result/1"]), [b"ok", b"de"])
        self.assertEqual(meter.bytes, {"weights_download": 2})
        self.assertFalse(meter.seconds)
        self.clock.assert_not_called()

    def test_chunk_diagnostics_and_step_reset_with_or_without_value_timing(self):
        for timed in (False, True):
            with self.subTest(timed=timed):
                meter = PayloadMeter(self.store, time_values=timed)
                self.clock.side_effect = ([0, 1, 2, 5] if timed else []) + [10, 12, 20, 24]
                meter.begin_step("step/result")
                meter.set("step/rank1", b"g")
                meter.get("step/result")
                meter.get("step/result/0")
                meter.multi_get(["step/result/1", "step/result/2"])
                self.assertEqual(meter.bytes, {"gradient_upload": 1, "weights_download": 15})
                self.assertEqual(meter.seconds, {"gradient_upload": 1, "weights_download": 9} if timed else {})
                self.assertEqual(meter.weight_read["expected_chunks"], 3)
                self.assertEqual(meter.weight_read["requests"], [
                    dict(kind="get", indices=[0], seconds=2),
                    dict(kind="multi_get", indices=[1, 2], seconds=4),
                ])
                self.assertEqual(meter.weight_read["chunks"], [
                    dict(index=0, value_bytes=3, get_seconds=2),
                    dict(index=1, value_bytes=2, get_seconds=None),
                    dict(index=2, value_bytes=1, get_seconds=None),
                ])
                meter.begin_step("next/result")
                self.assertFalse(meter.bytes)
                self.assertFalse(meter.seconds)
                self.assertIsNone(meter.weight_read)
                self.assertEqual(meter.result_key, "next/result")
