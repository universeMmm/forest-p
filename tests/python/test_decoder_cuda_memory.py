"""Check the decoder worker's allocator sampling boundaries without requiring a GPU."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import setUpModule, torch


class DecoderCudaMemoryTests(unittest.TestCase):
    def worker_report(self, device):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import _torch_ops

        # A non-root rank reports through the same Store used by the coordinator.
        args = SimpleNamespace(rank=1, devices=["cpu", device], mode="hybrid", cpu_threads=1,
                               steps=1, batch=2, seed=1, microbatches=[1, 1], schedule="fixed",
                               lengths=None, announce_next_length=False, expected_trainer_sha=None,
                               cpu_thread_changes={})
        model = torch.nn.Linear(1, 1, bias=False)
        model.to = Mock(return_value=model)
        meter = SimpleNamespace(begin_step=Mock(), bytes={}, weight_read=False)
        trainer = Mock(prefix="test", _groups=[], _batch_weight_chunks=False,
                       _warm_allocation_rank=None, _warm_allocation_mixed_caps=None)
        trainer._wide_uplink = None
        trainer.report.return_value = {"operator_routing": {"device": device, "workloads": []}}
        store = Mock()
        events = []
        store.set.side_effect = lambda key, value: events.append(key)
        api = SimpleNamespace(device=torch.device, __version__=torch.__version__, cuda=Mock(), backends=Mock(),
                              set_num_threads=Mock(), set_float32_matmul_precision=Mock(), get_num_threads=lambda: 1)
        api.backends.mps.get_name.return_value = "MPS"
        api.cuda.current_device.return_value = 3
        api.cuda.get_device_name.return_value = "GPU"
        for name, value in (("reset_peak_memory_stats", None), ("memory_allocated", 110),
                            ("memory_reserved", 256), ("max_memory_allocated", 190),
                            ("max_memory_reserved", 256)):
            getattr(api.cuda, name).side_effect = lambda idx, n=name, v=value: events.append((n, idx)) or v
        with (patch.object(cli, "torch", api),
              patch.object(cli, "time", SimpleNamespace(perf_counter=lambda: events.append("clock") or 1)),
              patch.dict(cli.PARAMETER_COUNTS, tiny=1),
              patch.object(cli.tiny, "TinyDecoder", return_value=model),
              patch.object(cli, "make_store", return_value=store),
              patch.object(cli, "share_tokens", return_value=torch.zeros(1, 1, 1)),
              patch.object(cli, "make_measured_trainer", return_value=(trainer, meter)),
              patch.object(cli, "measured_trainer_step", side_effect=lambda *a, **kw: events.append("step")),
              patch.object(cli.common, "check_sources"),
              patch.object(cli.common, "sync", side_effect=lambda d: events.append("sync")),
              patch.object(cli.common, "tensor_digest", side_effect=lambda tensors: events.append("digest")),
              patch.object(_torch_ops, "backend_info", return_value={"implementation": "test"})):
            cli.worker(args)
        key, value = store.set.call_args.args
        self.assertEqual(key, "worker/1")
        self.assertEqual(json.loads(value)["operator_routing"], trainer.report.return_value["operator_routing"])
        return json.loads(value), events[events.index("sync"):], api.cuda

    def test_cuda_peak_window_and_device(self):
        for device, index in (("cuda:1", 1), ("cuda", 3)):
            with self.subTest(device=device):
                worker, events, cuda = self.worker_report(device)
                self.assertEqual(events, [
                    "sync", ("reset_peak_memory_stats", index), ("memory_allocated", index),
                    ("memory_reserved", index), "ready/1", "clock", "step", "sync", "finished/1",
                    "clock", ("max_memory_allocated", index), ("max_memory_reserved", index),
                    "digest", "worker/1"])
                self.assertEqual(worker["device"], device)
                self.assertEqual(worker["cuda_memory"], dict(
                    device_index=index, baseline_allocated_bytes=110, baseline_reserved_bytes=256,
                    peak_allocated_bytes=190, peak_reserved_bytes=256,
                    peak_allocated_increase_bytes=80, peak_reserved_increase_bytes=0))
                cuda.synchronize.assert_not_called()

    def test_cpu_and_mps_do_not_touch_cuda(self):
        for device in ("cpu", "mps"):
            with self.subTest(device=device):
                worker, _, cuda = self.worker_report(device)
                self.assertNotIn("cuda_memory", worker)
                self.assertEqual(cuda.mock_calls, [])
