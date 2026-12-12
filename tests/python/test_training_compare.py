"""Regression test for complete paired outputs when individual training arms fail."""

from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
from importlib.metadata import PackageNotFoundError
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from benchmarks import train

if torch is not None:
    import forest_p
    from benchmarks.devices import activation_dtype
    from benchmarks.tiny_decoder import Corpus, MEDIUM, TINY, TinyDecoder, Training, model_source_sha256, validation_losses


class CompareTest(unittest.TestCase):
    def test_corpus_keeps_token_ids_splits_and_batch_order(self):
        config = replace(TINY, batch=3, length=4)
        ascii_text = "".join(map(chr, reversed(range(128)))) * 2
        unicode_text = "λ🗣你好." * 12
        for text in (ascii_text, unicode_text, ""):
            with self.subTest(text=text[:8]):
                corpus = Corpus(text, config)
                alphabet = sorted(set(text))
                ids = {char: index for index, char in enumerate(alphabet)}
                reference = torch.tensor([ids[char] for char in text], dtype=torch.long)
                cut = len(reference) * 9 // 10
                self.assertEqual(corpus.alphabet, alphabet)
                torch.testing.assert_close(corpus.train, reference[:cut])
                torch.testing.assert_close(corpus.valid, reference[cut:])
                if cut > config.length:
                    generator = torch.Generator().manual_seed(13)
                    starts = torch.randint(cut - config.length, (config.batch,), generator=generator)
                    expected = reference[starts[:, None] + torch.arange(config.length + 1)]
                    generator.manual_seed(13)
                    x, y = corpus.batch(generator, torch.device("cpu"))
                    torch.testing.assert_close(x, expected[:, :-1])
                    torch.testing.assert_close(y, expected[:, 1:])

        # Older PyTorch versions report the global default inside a scoped device.
        with torch.device("meta"), patch.object(torch, "get_default_device", return_value=torch.device("cpu")):
            corpus = Corpus(ascii_text, config)
        self.assertEqual({corpus.train.device.type, corpus.valid.device.type, corpus.offsets.device.type}, {"meta"})

    def test_validation_matches_unpadded_next_character_loss(self):
        config = replace(TINY, batch=2, length=4)
        batches = []

        def predict(inputs):
            return torch.nn.functional.one_hot((inputs + 1) % 4, 4).float() * 2

        def forward(inputs):
            batches.append(inputs.clone())
            return predict(inputs)

        session = SimpleNamespace(model=torch.nn.Identity(), forward=forward, config=config,
                                  device=torch.device("cpu"), autocast=nullcontext)
        tokens = torch.tensor([0, 1, 1, 3, 0, 2, 3, 0, 1, 3, 0, 2])
        for count in (8, 11):
            with self.subTest(count=count):
                batches.clear()
                session.corpus = SimpleNamespace(valid=tokens[:count + 1])
                expected = torch.nn.functional.cross_entropy(predict(tokens[:count]), tokens[1:count + 1])
                self.assertAlmostEqual(Training.validation(session), expected.item(), places=6)
                self.assertTrue(all(inputs.shape == (2, 4) for inputs in batches))
                feed = torch.cat(batches).flatten()
                torch.testing.assert_close(feed[:count], tokens[:count])
                self.assertTrue(torch.all(feed[count:] == 0))

    def test_gathered_windows_match_reference_across_ranks_and_sampler_restore(self):
        for config in (TINY, MEDIUM):
            corpus = Corpus("Wherefore art thou Romeo? " * 100, config)
            rng = torch.Generator().manual_seed(102)
            reference = torch.Generator().manual_seed(102)
            for _ in range(4):
                saved = rng.get_state()
                starts = torch.randint(len(corpus.train) - config.length, (config.batch,), generator=reference)
                expected = corpus.train[starts[:, None] + corpus.offsets]
                shards = [corpus.rows(part, "cpu") for part in starts.chunk(2)]
                self.assertTrue(torch.equal(torch.cat(shards), expected))
                for _ in range(2):
                    rng.set_state(saved)
                    x, y = corpus.batch(rng, torch.device("cpu"))
                    self.assertTrue(torch.equal(x, expected[:, :-1]) and torch.equal(y, expected[:, 1:]))
                    self.assertTrue(torch.equal(rng.get_state(), reference.get_state()))
                    self.assertEqual(x.untyped_storage().data_ptr(), y.untyped_storage().data_ptr())
            # A repeated final row must be safe to modify without aliasing the corpus or its sibling.
            last = len(corpus.train) - config.length - 1
            rows = corpus.rows(torch.tensor([last, last, 0]), "cpu")
            rows[0].fill_(-1)
            self.assertTrue(torch.equal(rows[1], corpus.train[last:]))
            self.assertTrue(torch.equal(rows[2], corpus.train[:config.length + 1]))
            self.assertFalse(torch.any(corpus.train < 0))

    def test_cuda_validation_scope_reuses_only_current_weights(self):
        # Exercise the CUDA scope decision with real CPU BF16 autocast and no CUDA dependency.
        from unittest.mock import Mock
        from torch.nn import functional as F

        model = torch.nn.Linear(4, 4, bias=False)
        packets = [torch.arange(n) % 4 for n in (9, 9, 4)]
        def forward(ids):
            return model(F.one_hot(ids, 4).float())

        def score(device, expected_scopes):
            cast = Mock(side_effect=lambda: torch.autocast("cpu", dtype=torch.bfloat16))
            with torch.no_grad():
                values, count = validation_losses(forward, packets, 2, 4, torch.device(device), cast)
            self.assertEqual(cast.call_count, expected_scopes)
            self.assertEqual(count, 19)
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            return torch.stack(values)

        with torch.no_grad():
            model.weight.zero_()
        initial = score("cuda", 1)
        self.assertTrue(torch.equal(initial, score("cpu", 3)))
        with torch.no_grad():
            model.weight.copy_(torch.eye(4).roll(1, 0) * 4)
        updated = score("cuda", 1)
        self.assertTrue(torch.equal(updated, score("cpu", 3)))
        self.assertTrue(torch.all(updated < initial))
        with self.assertRaisesRegex(RuntimeError, "validation interrupted"):
            validation_losses(Mock(side_effect=RuntimeError("validation interrupted")), packets, 2, 4,
                              torch.device("cuda"), lambda: torch.autocast("cpu", dtype=torch.bfloat16))
        self.assertFalse(torch.is_autocast_enabled("cpu"))

    def test_cuda_sampling_and_validation_on_nondefault_stream(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16 CUDA")
        config = replace(TINY, layers=1, width=32, heads=2, ffn=64, length=16, batch=2)
        corpus = Corpus("All the world's a stage. " * 40, config)
        with torch.cuda.stream(torch.cuda.Stream()):
            session = Training(corpus, seed=42, device="cuda", dtype=torch.bfloat16, enabled=False)
            rng = torch.Generator().manual_seed(43)
            inputs = [corpus.batch(rng, "cpu") for _ in range(4)]
            rng.manual_seed(43)
            copied = [corpus.batch(rng, session.device) for _ in range(4)]
            for expected, actual in zip(inputs, copied):
                self.assertTrue(all(torch.equal(x, y.cpu()) for x, y in zip(expected, actual)))
            for _ in range(2):
                rng_state = session.generator.get_state()
                loss = session.validation()
                self.assertTrue(torch.equal(session.generator.get_state(), rng_state))
                valid = corpus.valid.to(session.device)
                packets = [valid[i:i+33] for i in range(0, len(valid)-1, 32)]
                with torch.no_grad():
                    values, count = validation_losses(session.forward, packets, 2, 16, torch.device("cpu"),
                                                       session.autocast)
                self.assertEqual(loss, torch.stack(values).cpu().double().sum().item() / count)
                session.step()

    def test_distributed_validation_preserves_rank_chunks_and_masked_tail(self):
        from benchmarks import distributed_train
        from torch.nn import functional as F

        tokens = torch.tensor([0, 3, 2, 1, 1, 1, 2, 3, 3, 1, 2, 2, 3, 2, 0, 2, 1, 3, 0, 2, 2, 3])
        batches = []

        def predict(inputs):
            return F.one_hot((inputs + 1) % 4, 4).float() * 2

        class Model(torch.nn.Module):
            def forward(self, inputs):
                batches.append(inputs.clone())
                return predict(inputs)

        # An explicit CPU index exercises the packed-copy path without a GPU.
        for device in (torch.device("cpu"), torch.device("cpu:0")):
            for total in (6, 21):
                losses = F.cross_entropy(predict(tokens[:total]), tokens[1:total + 1], reduction="none").double()
                for rank in (0, 1):
                    with self.subTest(device=device, total=total, rank=rank):
                        batches.clear()
                        starts = range(rank * 8, total, 16)
                        slices = [slice(start, min(start + 8, total)) for start in starts]
                        targets = sum(part.stop - part.start for part in slices)
                        local_loss = sum(losses[part].sum().item() for part in slices)

                        def reduce(metrics):
                            torch.testing.assert_close(metrics, metrics.new_tensor([local_loss, targets]))
                            metrics.copy_(metrics.new_tensor([losses.sum().item(), total]))

                        session = SimpleNamespace(rank=rank, world_size=2, device=device)
                        corpus = SimpleNamespace(valid=tokens[:total + 1])
                        with (
                            patch.multiple(distributed_train, BATCH=2, LENGTH=4),
                            patch.object(distributed_train.dist, "all_gather_object") as all_gather,
                            patch.object(distributed_train.dist, "all_reduce", side_effect=reduce) as all_reduce,
                        ):
                            loss = distributed_train.validation(Model(), session, corpus, torch.float32)
                        all_gather.assert_called_once_with([None, None], None)
                        all_reduce.assert_called_once()
                        self.assertAlmostEqual(loss, losses.mean().item(), places=7)
                        expected = [F.pad(tokens[part], (0, 8 - (part.stop - part.start))).reshape(2, 4)
                                    for part in slices]
                        torch.testing.assert_close(batches, expected, rtol=0, atol=0)

    def test_zero2_training_accepts_importable_deepspeed_without_package_metadata(self):
        from benchmarks import distributed_train

        session = SimpleNamespace(rank=0, world_size=1, device=torch.device("cpu"), backend="gloo")
        with tempfile.TemporaryDirectory() as work:
            data = Path(work) / "fixture"
            data.write_bytes(b"abc")
            args = SimpleNamespace(data=data, engine="zero2", forest="off", precision="fp32",
                                   global_batch=1, steps=1, warmup=0, seed=101, resume=None, save=None, probe=False)
            # Stand in for the CUDA-only runtime after a successful DeepSpeed import.
            with (patch.object(distributed_train, "checked_data", bytes.decode),
                  patch.object(distributed_train, "TinyDecoder", return_value=torch.nn.Linear(1, 1)),
                  patch.object(distributed_train, "prepare_engine", return_value=object()),
                  patch.object(distributed_train, "training_step"),
                  patch.object(distributed_train, "validation", return_value=2.5),
                  patch.object(distributed_train, "synchronized_time", side_effect=(1., 2., 3.) * 2),
                  patch.object(distributed_train.dist, "all_reduce")):
                with patch.object(distributed_train, "version", side_effect=PackageNotFoundError("deepspeed")):
                    result = distributed_train.run(args, session, 0.)
                self.assertIsNone(result["deepspeed"])
                with patch.object(distributed_train, "version", return_value="1.2.3"):
                    result = distributed_train.run(args, session, 0.)
                self.assertEqual(result["deepspeed"], "1.2.3")

    def test_mps_probe_checks_plain_forward_and_shared_backward_on_fixed_routes(self):
        from benchmarks.devices import profile

        with torch.device("meta"):
            model = TinyDecoder(65, enabled=True)
        session = SimpleNamespace(device=torch.device("mps"), config=TINY, dtype=torch.float32, model=model)
        ops = SimpleNamespace(_route=lambda *args: False)  # The trained learner prefers native.
        unsupported = SimpleNamespace(supports=lambda *args: False)
        plain = SimpleNamespace(supports=lambda *args: True)
        modules = {"forest_p._torch_ops": ops, "forest_p._mps_mlp": unsupported,
                   "forest_p._mps_attention": unsupported, "forest_p._mps_plain_norm": plain}
        norm, residual, backward = ("forest_p::mps_rms_norm", "forest_p::mps_residual_rms_norm",
                                    "forest_p::mps_residual_rms_norm_backward")
        events = []

        def step():
            events.clear()
            if ops._route("rms_norm", None):
                for name, count in ((norm, forwards), (residual, residuals), (backward, backwards)):
                    events.extend([SimpleNamespace(name=name)] * count)

        session.step = step
        trace = SimpleNamespace(events=lambda: events)
        with patch.dict(sys.modules, modules), patch("benchmarks.devices.sync"), \
             patch.object(torch.profiler, "profile", return_value=nullcontext(trace)):
            for session.norm_layout, forwards, residuals in (("legacy", 0, 4), ("standalone", 5, 4),
                                                            ("combined", 1, 8)):
                backwards = forwards + residuals
                result = profile(session, True)
                self.assertEqual(result["norm_layout"], session.norm_layout)
                self.assertEqual(result["forest_hits"][norm], forwards)
                self.assertFalse(ops._route("rms_norm", None))
            forwards = 0
            with self.assertRaisesRegex(RuntimeError, "1 MPS RMSNorm forward"):
                profile(session, True)
            forwards, backwards = 1, 8
            with self.assertRaisesRegex(RuntimeError, "forward and backward call counts"):
                profile(session, True)
            forwards = 0
            with patch.object(plain, "supports", return_value=False):
                self.assertEqual(profile(session, True)["forest_hits"][norm], 0)
            model.tokens.weight.requires_grad_(False)
            model.positions.weight.requires_grad_(False)
            self.assertEqual(profile(session, True)["forest_hits"][norm], 0)

    def test_stage_profiler_reports_the_optimizer_used_in_each_arm(self):
        from benchmarks import profile_mps

        config = replace(TINY, layers=1, width=16, heads=2, ffn=64, batch=2, length=8)
        with tempfile.TemporaryDirectory() as work:
            data = Path(work) / "input.txt"
            output = Path(work) / "report.json"
            data.write_text("Something wicked this way comes. " * 4)
            argv = ["profile_mps", "--data", str(data), "--output", str(output), "--engine", "eager",
                    "--warmup", "1", "--steps", "1", "--adamw", "forest-p", "--native-adamw", "foreach"]
            with patch.object(sys, "argv", argv), patch.dict(profile_mps.WORKLOADS, tiny=config), \
                 patch.object(profile_mps, "checked_data", bytes.decode), \
                 patch.object(profile_mps, "metadata", return_value={}), \
                 patch.object(profile_mps, "select", return_value=(torch.device("cpu"), torch.float32)), \
                 patch.object(torch.mps, "synchronize"), redirect_stdout(io.StringIO()):
                profile_mps.main()
                report = json.loads(output.read_text())
                argv[-1] = "fused"
                argv.extend(["--arm", "off", "--verify-hooks"])
                static = dict(static_dispatch=True, pre=False, post=False)
                with patch.object(profile_mps, "optimizer_hooks", return_value=static):
                    profile_mps.main()
                native = json.loads(output.read_text())
                argv[-2] = "on"
                with patch.object(profile_mps, "optimizer_hooks", return_value=static), \
                     self.assertRaisesRegex(RuntimeError, "Unexpected optimizer hooks"):
                    profile_mps.main()
        self.assertEqual(report["optimizer"], "AdamW")
        self.assertEqual(report["optimizer_configs"], {
            "on": dict(requested="forest-p", fused=False, foreach=False),
            "off": dict(requested="foreach", fused=False, foreach=True)})
        self.assertEqual(native["optimizer_configs"], {"off": dict(requested="fused", fused=True, foreach=False)})
        self.assertEqual(native["optimizer_hooks"], static)

    def test_automatic_precision_checks_the_selected_cuda_card(self):
        card = torch.device("cuda:1")
        with patch.object(torch.cuda, "device", return_value=nullcontext()) as active, \
             patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)) as capability, \
             patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(activation_dtype(card), torch.bfloat16)
            active.assert_called_once_with(card)
            capability.assert_called_once_with(card)
        with patch.object(torch.cuda, "device", return_value=nullcontext()), \
             patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
            self.assertEqual(activation_dtype(card), torch.float32)
            with self.assertRaisesRegex(RuntimeError, "native BF16"):
                activation_dtype(card, "bf16")

    def test_tiny_fused_adamw_default_is_scoped_to_measured_m5_precision(self):
        with patch("forest_p.optim._supports_fused_m5", return_value=True):
            self.assertTrue(TINY.fused_adamw(torch.device("mps"), torch.float32))
            self.assertFalse(TINY.fused_adamw(torch.device("mps"), torch.bfloat16))
            self.assertFalse(replace(TINY, batch=4).fused_adamw(torch.device("mps"), torch.float32))
        with patch("forest_p.optim._supports_fused_m5", return_value=False):
            self.assertFalse(TINY.fused_adamw(torch.device("mps"), torch.float32))
            self.assertFalse(TINY.fused_adamw(torch.device("cpu"), torch.float32))

    def test_training_places_parameters_and_batches_without_manual_selection(self):
        config = replace(TINY, layers=1, width=16, heads=2, ffn=64, batch=2, length=8)
        corpus = Corpus("Something wicked this way comes. " * 4, config)
        for options, target in (({}, forest_p.device), ({"device": "cpu"}, torch.device("cpu"))):
            with self.subTest(options=options):
                session = Training(corpus, seed=17, **options)
                self.assertEqual(session.device, target)
                parameter = session.model.head.weight
                self.assertEqual(parameter.device.type, target.type)
                if target.index is not None:
                    self.assertEqual(parameter.device.index, target.index)
                initial = parameter.detach().clone()
                loss = session.step()
                self.assertEqual(loss.device, parameter.device)
                self.assertTrue(torch.isfinite(loss).item())
                self.assertFalse(torch.equal(initial, parameter))

    def test_fixed_budget_and_time_to_quality(self):
        for config, quick, goal_at, budget, stop, target in (
            (MEDIUM, False, 375, 400, 400, 375),
            (MEDIUM, False, 400, 400, 400, 400),
            (MEDIUM, False, 450, 400, 450, 450),
            (MEDIUM, False, None, 400, 1200, None),
            (MEDIUM, True, None, 6, 6, None),
            (TINY, False, None, 1000, 1000, None),
        ):
            with self.subTest(config=config.name, quick=quick, goal_at=goal_at):
                state = SimpleNamespace(steps=0, seconds=0.)

                def step():
                    state.steps += 1
                    state.seconds += 1.

                def validate():
                    state.seconds += .25
                    return config.target if state.steps == goal_at else config.target + .1

                session = SimpleNamespace(config=config, device=torch.device("cpu"), step=step, validation=validate)
                with patch("benchmarks.train.time.perf_counter", side_effect=lambda: state.seconds):
                    result = train.train(session, origin=0., quick=quick)
                curve = {point["step"]: point for point in result["validation"]}
                self.assertEqual(list(curve), list(range(6 if quick else 25, stop + 1, 6 if quick else 25)))
                self.assertEqual(result["fixed_budget"], curve[budget])
                self.assertEqual(result["target_step"], target)
                self.assertEqual(result["target_s"], None if target is None else curve[target]["seconds"])
                self.assertEqual(result["latency_after_step"], stop)
                self.assertEqual(state.steps, stop + (3 if quick else 25))

    def test_workload_model_batch_and_schedule_agree(self):
        for config, params, shape, steps, goal in (
            (TINY, 3_214_080, (16, 128), 1000, 2.50),
            (MEDIUM, 25_503_232, (4, 512), 400, 2.40),
        ):
            with self.subTest(workload=config.name):
                corpus = Corpus("The play's the thing! " * 80, config)
                x, y = corpus.batch(torch.Generator().manual_seed(5), torch.device("cpu"))
                self.assertEqual(tuple(x.shape), shape)
                torch.testing.assert_close(x[:, 1:], y[:, :-1])
                with torch.device("meta"):
                    model = TinyDecoder(65, enabled=False, config=config)
                    logits = model(torch.empty(shape, dtype=torch.long))
                self.assertEqual(tuple(logits.shape), (*shape, 65))
                self.assertEqual(sum(p.numel() for p in model.parameters()), params)
                self.assertEqual(train.schedule(False, config), (25, 100, steps, 25, 25))
                self.assertEqual(config.target, goal)
                self.assertEqual(config.fused_adamw(torch.device("mps")), config == MEDIUM)

    def test_failed_compile_pair_keeps_eager_result_and_returns_failure(self):
        def worker(args, name, engine, seed, enabled, probe=False, competitor=None):
            if engine == "compile" and enabled and not probe:
                raise RuntimeError("CUDA out of memory")
            if competitor == "transformer-engine":
                raise RuntimeError("unsupported test device")
            speed = 4 if competitor == "liger" else (2 if enabled else 1)
            return dict(engine=engine, enabled=enabled, seed=seed, steady_tokens_s=speed,
                        model_source_sha256=model_source_sha256(),
                        target_s=3, validation=[dict(loss=2)], peak_allocated_bytes=10,
                        p50_step_ms=2, p95_step_ms=3)

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root / "fixture"
            data.touch()
            args = SimpleNamespace(workload="tiny", output=root / "results", data=data, pairs=2, device="cuda", precision="fp32",
                                   engines=["eager", "compile"], competitors=["liger", "transformer-engine"], quick=True)
            devices = SimpleNamespace(select=lambda *a, **kw: (torch.device("cuda"), torch.float32),
                                      metadata=lambda device: {})
            with patch.dict(sys.modules, {"benchmarks.devices": devices}), \
                 patch.multiple(train, checked_data=lambda raw: "abc",
                                run_worker=worker), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Incomplete cuda"):
                    train.compare(args)
            summary = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summary["paired"]), {"eager"})
            self.assertEqual(summary["paired"]["eager"]["throughput_change"]["n"], 2)
            self.assertEqual(summary["incomplete_modes"], {"compile/on": "CUDA out of memory",
                                                         "eager/transformer-engine": "unsupported test device",
                                                         "compile/transformer-engine": "unsupported test device"})
            vendor = summary["competitors"]["eager/liger"]["paired"]
            self.assertAlmostEqual(vendor["forest_vs_competitor"]["throughput_change"]["percent"], -50.0)
            self.assertAlmostEqual(vendor["competitor_vs_native"]["throughput_change"]["percent"], 300.0)
            self.assertEqual(list(summary["competitors"]["compile/liger"]["paired"]), ["competitor_vs_native"])
            self.assertIsNone(summary["versus_fastest_observed_native"])
            self.assertIn("CUDA out of memory", (args.output / "summary.md").read_text(encoding="utf-8"))

    def test_worker_rejects_nonfinite_report_and_preserves_previous_result(self):
        from benchmarks import devices, tiny_decoder

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data, output = root / "fixture", root / "result.json"
            data.write_bytes(b"abc")
            previous = '{"status":"complete"}\n'
            output.write_text(previous, encoding="utf-8")
            args = SimpleNamespace(data=data, result=output, workload="tiny", device="cpu", precision="fp32",
                                   enabled=False, competitor=None, seed=101, engine="eager", probe=False,
                                   quick=True, origin=0.)
            session = SimpleNamespace(model=torch.nn.Identity(), norm_layout="legacy", competitor_info=None,
                                      optimizer=SimpleNamespace(param_groups=[]))
            metrics = dict(steady_tokens_s=4., target_s=float("nan"))
            with (patch.object(devices, "select", return_value=(torch.device("cpu"), torch.float32)),
                  patch.object(devices, "metadata", return_value={}),
                  patch.object(tiny_decoder, "Training", return_value=session),
                  patch.object(train, "checked_data", bytes.decode),
                  patch.object(train, "train", side_effect=lambda *a, **kw: metrics.copy())):
                with self.assertRaisesRegex(ValueError, "Out of range float"):
                    train.worker(args)
                self.assertEqual(output.read_text(encoding="utf-8"), previous)
                self.assertEqual(set(root.iterdir()), {data, output})

                metrics["target_s"] = None
                train.worker(args)
            published = output.read_text(encoding="utf-8")
            self.assertTrue(published.endswith("\n"))
            self.assertEqual(json.loads(published)["steady_tokens_s"], 4.)

    def test_invalid_worker_result_keeps_completed_comparison(self):
        model_sha = model_source_sha256()
        failed_result = "run-compile-101-on.json"

        def valid_record(engine, enabled):
            return dict(engine=engine, enabled=enabled, seed=101, steady_tokens_s=2 if enabled else 1,
                        model_source_sha256=model_sha, target_s=3, validation=[dict(loss=2)],
                        peak_allocated_bytes=None, p50_step_ms=2, p95_step_ms=3)

        def worker(command, **kwargs):
            destination = Path(command[command.index("--result") + 1])
            if destination.name == failed_result:
                if failed_contents is not None:
                    destination.write_text(failed_contents, encoding="utf-8")
            else:
                engine = command[command.index("--engine") + 1]
                enabled = "--enabled" in command
                record = valid_record(engine, enabled)
                if "--probe" in command:
                    record.pop("steady_tokens_s")
                destination.write_text(json.dumps(record), encoding="utf-8")
            return SimpleNamespace(returncode=0)

        no_throughput = valid_record("compile", True)
        no_throughput.pop("steady_tokens_s")
        cases = [('{"engine":', "Could not read"), (None, "Could not read"), ("[]", "JSON object"),
                 ("{}", "model_source_sha256"), ('{"model_source_sha256":null}', "model_source_sha256"),
                 (json.dumps(no_throughput), "steady_tokens_s")]
        cases.extend((json.dumps(dict(no_throughput, steady_tokens_s=value)), "steady_tokens_s")
                     for value in (0, "2", True, float("nan"), float("inf")))
        for failed_contents, reason in cases:
            with self.subTest(contents=failed_contents), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                data = root / "fixture"
                data.write_bytes(b"abc")
                args = SimpleNamespace(workload="tiny", output=root / "results", data=data, pairs=1,
                                       device="cpu", precision="fp32", engines=["eager", "compile"],
                                       competitors=[], quick=True)
                devices = SimpleNamespace(select=lambda *a, **kw: (torch.device("cpu"), torch.float32),
                                          metadata=lambda device: {})
                with patch.dict(sys.modules, {"benchmarks.devices": devices}), \
                     patch.object(train, "checked_data", bytes.decode), \
                     patch.object(train.subprocess, "run", side_effect=worker), redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "Incomplete cpu comparison"):
                        train.compare(args)

                summary = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(set(summary["paired"]), {"eager"})
                self.assertAlmostEqual(summary["paired"]["eager"]["throughput_change"]["percent"], 100.0)
                failures = json.loads((args.output / "failures.json").read_text(encoding="utf-8"))
                self.assertEqual(set(failures), {"compile/on"})
                self.assertIn(failed_result, failures["compile/on"])
                self.assertIn(reason, failures["compile/on"])
                self.assertIn(failed_result, (args.output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
