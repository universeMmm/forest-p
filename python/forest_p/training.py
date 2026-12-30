"""Replay a PyTorch job on one device or on the workers chosen by cluster.launch."""

from contextlib import ExitStack, contextmanager
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .cluster import AutoDevices

from . import select_device
from ._optional import require_torch
from ._token_batches import TokenBatches
from ._training_checkpoint import Checkpoints as Checkpoints, CheckpointSession, _RootResume
from ._training_safety import training_mode as _training_mode
from ._weights import export_weights as export_weights
from .hybrid import HybridTrainer


@dataclass
class TrainingResult:
    """The local replica and its trainer report. Only rank zero owns optimizer and validation."""

    model: object
    optimizer: object | None
    report: dict
    validation: object | None
    scheduler: object | None = None

    @property
    def selection(self) -> dict | None:
        """Device decision, finalized after LocalTraining.run. Direct runs return None."""
        return self.report.get("device_selection")


@contextmanager
def _random_streams(torch, device, seed):
    """Save the caller's RNGs without initializing any unrelated accelerators."""
    with ExitStack() as stack:
        stack.callback(random.setstate, random.getstate())
        random.seed(seed)
        numpy = sys.modules.get("numpy")
        if numpy is not None:
            stack.callback(numpy.random.set_state, numpy.random.get_state())
            numpy.random.seed(seed % (1 << 32))
        stack.callback(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            stack.enter_context(torch.cuda.device(device))
            stack.callback(torch.cuda.set_rng_state, torch.cuda.get_rng_state(device), device)
            torch.cuda.manual_seed(seed)
        elif device.type == "mps":
            stack.callback(torch.mps.set_rng_state, torch.mps.get_rng_state())
            torch.mps.manual_seed(seed)
        yield


def _timed_updates(trainer, update, cursor, steps, width):
    windows = []
    if cursor == steps:
        return windows
    # Each end doubles as the next start. Keep the clock and the extra
    # device fences outside individual updates, probes and saved history.
    trainer._sync()
    start = perf_counter()
    for first in range(cursor, steps, width):
        stop = min(first + width, steps)
        for index in range(first, stop):
            update(index)
        trainer._sync()
        end = perf_counter()
        windows.append(dict(first_step=first + 1, last_step=stop, training_seconds=end - start))
        start = end
    return windows


def _update_counts(report, history, normalization):
    report["optimizer_steps"] = sum(row.get("valid_tokens", 1) > 0 for row in history)
    if normalization == "tokens":
        report["valid_tokens"] = sum(row["valid_tokens"] for row in history)


@dataclass(frozen=True)
class TrainingJob:
    """A replayable training recipe. Pass job.probe to AutoDevices and call job.run(ctx)
    in the real worker. For a single device, call job.run(device="cpu") directly.

    model_factory() creates a fresh module in the desired training mode. On rank 0
    optimizer_factory(model) runs after moving the model to the selected device.
    batch(step, start, stop, device) returns samples [start, stop) of the global
    batch at zero-based step, on that device. It must replay the same samples
    independently of the rank or partition. Use indexed data or a local generator
    seeded by the step, never a shared iterator. loss(model, batch) returns a
    per-sample mean or (loss_sum, valid_count) as specified by HybridTrainer.step.
    Model construction and training updates enable autograd even inside a
    caller's no_grad or inference_mode block. Validation still uses no_grad.

    Every rank needs access to the same data and recipe. Use importable, picklable
    callbacks for spawned workers. Factories and callbacks must not mutate shared
    state or publish checkpoints during probes. Python, already imported NumPy,
    PyTorch CPU and the selected accelerator use scoped default RNGs. Run in a
    dedicated process without other concurrent users of these RNGs.

    scheduler_factory(optimizer) optionally builds a rank-zero scheduler whose
    step() takes no arguments. It advances only on actual optimizer updates.
    checkpoints commits completed batches. Resumed steps denotes the total
    target, including previously committed batches. Probes never load or save
    checkpoints. Use fixed multi-worker partitions when checkpointing.
    frozen_base requires identical immutable parameters on each worker and
    an optimizer containing only trainable parameters. Snapshots remain full
    unless checkpoints.omit_frozen is explicitly enabled.

    timing_window_steps optionally adds timing_windows to rank zero's report.
    Each window covers up to that many new batches, starting at the current
    cursor. first_step and last_step are global, one-based and inclusive.
    training_seconds measures elapsed time on rank zero, synchronizing its
    device at window boundaries. It includes scheduler and checkpoint work,
    excluding setup, restoration and validation. With a validation callback,
    validation_seconds separately includes the synchronized evaluation and
    restoration of module training modes. Extra synchronization can
    affect throughput. Probes and saved histories omit these measurements.

    step_classes optionally gives one positive integer cost class per
    indexed batch, e.g. padded length. Supply the whole finite plan even
    when running a prefix. It must cover steps and is never extended by
    repetition. A bound job.probe samples these classes automatically.
    Keep the plan identical on resume and identify the data in workload.
    A TokenBatches callback supplies its own step_classes and requires
    the same batch size plus normalization="tokens".
    """

    model_factory: Callable
    optimizer_factory: Callable
    batch: Callable
    loss: Callable
    _: KW_ONLY
    steps: int
    batch_size: int
    microbatch_size: int | None = None
    normalization: str = "samples"
    validate: Callable | None = None
    seed: int = 0
    dynamic: bool = True
    scheduler_factory: Callable | None = None
    checkpoints: Checkpoints | None = None
    frozen_base: bool = False
    timing_window_steps: int | None = None
    step_classes: tuple[int, ...] = ()

    def __post_init__(self):
        for name in ("model_factory", "optimizer_factory", "batch", "loss", "validate", "scheduler_factory"):
            value = getattr(self, name)
            if name in ("validate", "scheduler_factory") and value is None:
                continue
            if not callable(value):
                raise TypeError(f"{name} must be callable")
        for name in ("steps", "batch_size", "microbatch_size", "timing_window_steps"):
            value = getattr(self, name)
            if name in ("microbatch_size", "timing_window_steps") and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.normalization not in ("samples", "tokens"):
            raise ValueError("normalization must be 'samples' or 'tokens'")
        if type(self.seed) is not int or not 0 <= self.seed < 1 << 64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if type(self.dynamic) is not bool:
            raise ValueError("dynamic must be a boolean")
        if type(self.frozen_base) is not bool:
            raise ValueError("frozen_base must be a boolean")
        if isinstance(self.batch, TokenBatches):
            if self.batch_size != self.batch.batch_size or self.normalization != "tokens":
                raise ValueError("TokenBatches requires matching batch_size and normalization='tokens'")
            if self.step_classes not in ((), self.batch.step_classes):
                raise ValueError("step_classes differs from the TokenBatches plan")
            object.__setattr__(self, "step_classes", self.batch.step_classes)
        if (type(self.step_classes) is not tuple
                or self.step_classes and len(self.step_classes) < self.steps
                or any(type(n) is not int or not 0 < n < 2**63 for n in self.step_classes)):
            raise ValueError("step_classes must be a tuple of positive 63-bit integers covering all steps")
        if self.checkpoints is not None and not isinstance(self.checkpoints, Checkpoints):
            raise TypeError("checkpoints must be a Checkpoints configuration")
        if self.checkpoints is not None and self.checkpoints.omit_frozen and not self.frozen_base:
            raise ValueError("omit_frozen requires frozen_base=True")

    @property
    def _plan_digest(self):
        from ._probe_schedule import plan_digest

        if isinstance(self.batch, TokenBatches):
            return self.batch.plan_sha256
        return plan_digest(self.step_classes) if self.step_classes else None

    def local(self, workload: str, *, device=None, checkpoint_dir=None, checkpoint_interval=None,
              resume=False, **options) -> "LocalTraining":
        """Prepare a same-process run on a single local device.

        Omit device or pass "auto" to decide at launch. For a manual baseline
        use "cpu", "mps" or "cuda:N". Extra options go to AutoDevices.
        Use a stable workload key identifying the model, inputs and settings.
        The checkpoint_dir shorthand uses this key for snapshots too. Include
        the data order and seed when resuming. With an existing Checkpoints
        configuration, its own key and interval are preserved instead.

        Resume uses the saved local device without probing. The total target
        is job.steps. Use job.run(device=...) for direct-run checkpoints and
        cluster.launch for joint training or changes to the worker group.
        """
        from .cluster import AutoDevices

        reserved = {"steps", "probe", "fixed_ranks", "fixed_devices", "inline_single", "local_single_trials"}
        invalid = reserved.intersection(options)
        if invalid:
            raise TypeError("TrainingJob.local controls " + ", ".join(sorted(invalid)))
        if type(resume) is not bool:
            raise ValueError("resume must be a boolean")
        spec = self.checkpoints
        if checkpoint_dir is not None:
            if spec is not None:
                raise ValueError("Use checkpoint_dir or job.checkpoints, not both")
            interval = 1 if checkpoint_interval is None else checkpoint_interval
            spec = Checkpoints(checkpoint_dir, workload, interval=interval, resume=resume)
        elif checkpoint_interval is not None:
            raise ValueError("checkpoint_interval requires checkpoint_dir")
        elif resume:
            if spec is None:
                raise ValueError("resume requires checkpoint_dir or job.checkpoints")
            spec = replace(spec, resume=True)
        job = self if spec is self.checkpoints else replace(self, checkpoints=spec)
        fixed = None if device is None or (type(device) is str and device == "auto") else (device,)
        options.setdefault("explain_selection", True)
        policy = AutoDevices(job.probe, steps=job.steps, workload=workload, fixed_devices=fixed,
                             inline_single=True, local_single_trials=True, **options)
        return LocalTraining(job, policy)

    def resume_root(self, *, device: str, host: str | None = None) -> TrainingResult:
        """Continue a stopped multi-worker job on its original rank zero only.

        Confirm that all old workers have stopped before calling this method.
        Supply the original Checkpoints (including the data revision), a fixed
        device and dynamic=False. The saved root must be node 0, local rank 0.
        host defaults to socket.gethostname(), as in cluster.launch. If the
        original launch used a custom host identifier, pass that exact value.

        The target is self.steps including the committed prefix. This runs
        inline with a private FileStore and no probes or remote connections.
        New snapshots continue the same workload. Once a single-rank suffix
        has been committed, continue with this method to keep that topology.
        Removing workers can change rounding and stochastic trajectories.
        """
        return self._resume_root(device=device, host=host)

    def _resume_root(self, *, device, host, verify=None):
        from .cluster import AutoDevices

        if self.checkpoints is None:
            raise ValueError("resume_root requires Checkpoints from the original job")
        if self.dynamic:
            raise ValueError("resume_root requires dynamic=False")
        if host is not None and (type(host) is not str or not host.strip()):
            raise ValueError("Expected a nonempty original host identifier")
        policy = AutoDevices(None, steps=self.steps, workload="resume_root", fixed_devices=(device,),
                             inline_single=True)
        job = replace(self, checkpoints=_RootResume.prepare(self.checkpoints))
        return _run_inline(job, policy, host, verify)

    @contextmanager
    def _session(self, ctx, device, *, probe=False):
        torch = require_torch()
        if ctx is not None and device is not None:
            raise ValueError("The cluster context already specifies the device")
        if ctx is None:
            device = select_device("auto" if device is None else device)
        else:
            device = ctx.device
        device = torch.device(device)
        rank = ctx.rank if ctx is not None else 0
        with _random_streams(torch, device, self.seed), ExitStack() as resources:
            model = self.model_factory()
            if not isinstance(model, torch.nn.Module):
                raise TypeError("model_factory must return a torch.nn.Module")
            model = model.to(device)
            optimizer = self.optimizer_factory(model) if not rank else None
            scheduler = self.scheduler_factory(optimizer) if not rank and self.scheduler_factory is not None else None
            recovery = None
            options = {}
            if self.checkpoints is not None and not probe:
                recovery = CheckpointSession(self, ctx, torch, device, model, optimizer, scheduler,
                                             resources=resources)
                if recovery.restored_base is not None:
                    options["_restored_base"] = recovery.restored_base
            if ctx is None:
                trainer = HybridTrainer(model, optimizer, None, rank=0, world_size=1, device=device,
                                        prefix="local", dynamic=self.dynamic, frozen_base=self.frozen_base, **options)
            else:
                trainer = ctx.trainer(model, optimizer, dynamic=self.dynamic, frozen_base=self.frozen_base, **options)

            scheduler_steps = 0

            def update(index):
                nonlocal scheduler_steps
                def compute(start, stop):
                    return self.loss(model, self.batch(index, start, stop, device))

                record = trainer.step(self.batch_size, compute, microbatch_size=self.microbatch_size,
                                      normalization=self.normalization)
                # A trial may replay a short job more than once. Schedulers
                # with a finite horizon (e.g. OneCycleLR) cannot advance past it.
                if scheduler is not None and record.get("valid_tokens", 1) and (
                        not probe or scheduler_steps < self.steps):
                    scheduler.step()
                    scheduler_steps += 1
                if recovery is not None:
                    recovery.commit(trainer, index + 1)
                return record

            try:
                # Initialization is common. Stochastic layers then use distinct rank streams.
                with _random_streams(torch, device, (self.seed + 1 + rank) % (1 << 64)):
                    if recovery is not None:
                        recovery.restore_progress(trainer)
                    yield trainer, update, scheduler, recovery
            finally:
                trainer.close()

    @contextmanager
    def probe(self, ctx=None, *worker_args, device=None):
        """Yield a disposable step(index) using the requested global batch.

        step_classes or AutoDevices.step_cycle may supply nonconsecutive indices. Only
        sampled updates run, in sample order. This does not fast-forward
        optimizer state, a learning-rate schedule or a checkpoint cursor.
        Use a cycle only when the indexed batches represent the cost of
        the actual job without executing intervening updates.
        """
        torch = require_torch()
        with ExitStack() as sessions:
            # The interval between probes belongs to the caller. Do not
            # enable gradients for its bookkeeping or for other callbacks.
            with _training_mode(torch):
                _, update, _, _ = sessions.enter_context(self._session(ctx, device, probe=True))

            def probe_step(index):
                with _training_mode(torch):
                    return update(index % self.steps)

            yield probe_step

    def run(self, ctx=None, *, device=None) -> TrainingResult:
        """Run the real job, including optional rank-zero validation under eval and no_grad."""
        with _training_mode(require_torch()), self._session(ctx, device) as (trainer, update, scheduler, recovery):
            cursor = recovery.cursor if recovery else 0
            windows = None
            explain = (ctx is not None and not trainer.rank
                       and "explanation" in (ctx.membership.selection or {}))
            if not trainer.rank and (self.timing_window_steps is not None or explain):
                width = self.timing_window_steps or self.steps
                measured = _timed_updates(trainer, update, cursor, self.steps, width)
                if explain:
                    ctx.report_training_time(sum(w["training_seconds"] for w in measured),
                                             steps=self.steps - cursor)
                if self.timing_window_steps is not None:
                    windows = measured
            else:
                for step in range(cursor, self.steps):
                    update(step)
            report = trainer.report()
            report["normalization"] = self.normalization
            _update_counts(report, report["history"], self.normalization)
            if windows is not None:
                # Use the actual post-dispatch allocations. A resumed history
                # may also have older rows with a different number of ranks.
                for window in windows:
                    rows = report["history"][window["first_step"] - 1:window["last_step"]]
                    window["samples_by_rank"] = [sum(row["allocations"][r] for row in rows)
                                                 for r in range(trainer.world_size)]
                    _update_counts(window, rows, self.normalization)
                report["timing_windows"] = windows
            if recovery is not None:
                report["resumed_from_step"] = recovery.cursor
                report["checkpoint"] = recovery.latest
                report["checkpoint_summary"] = dict(interval=self.checkpoints.interval, commits=recovery.commits,
                                                     skipped=recovery.skipped)
                if len(recovery.initial_topology) > trainer.world_size:
                    # Earlier rows retain their actual widths. The surviving
                    # ranks keep their original indices across every restart.
                    report["initial_topology"] = recovery.initial_topology
                    report["retired_samples_by_rank"] = [
                        sum(row["allocations"][r] for row in report["history"] if r < len(row["allocations"]))
                        for r in range(trainer.world_size, len(recovery.initial_topology))]
            if ctx is not None and ctx.membership.selection is not None:
                report["device_selection"] = ctx.membership.selection
            model = trainer.model
            validation = None
            if self.validate is not None and not trainer.rank:
                if windows is not None:
                    trainer._sync()
                    validation_start = perf_counter()
                modes = [(module, module.training) for module in model.modules()]
                try:
                    with trainer.torch.no_grad():
                        validation = self.validate(model.eval())
                finally:
                    for module, training in modes:
                        if module.training != training:
                            module.train(training)
                if windows is not None:
                    trainer._sync()
                    report["validation_seconds"] = perf_counter() - validation_start
            if self.frozen_base and not trainer.rank and (self.validate is not None or scheduler is not None):
                trainer._frozen_base.check_model(model, trainer.optimizer)
            return TrainingResult(model, trainer.optimizer, report, validation, scheduler)


@dataclass(frozen=True)
class LocalTraining:
    """A TrainingJob.local plan. Preview and launch always use the same store kind and host."""

    job: TrainingJob
    policy: "AutoDevices"

    def __post_init__(self):
        from .cluster import AutoDevices

        if (not isinstance(self.policy, AutoDevices) or not self.policy.local_single_trials
                or self.policy.probe.__self__ is not self.job or self.policy.fixed_ranks is not None
                or (self.policy.fixed_devices and len(self.policy.fixed_devices) != 1)):
            raise ValueError("Use job.local() to bind a single-device policy to this job")
        spec = self.job.checkpoints
        if spec is not None and spec.resume:
            if spec.allow_shrink:
                raise ValueError("Use cluster.launch for allow_shrink")
            if self.policy.fixed_devices:
                raise ValueError("Omit device on resume to use the saved device")

    def preview(self) -> dict:
        """Inspect the decision without opening a store or running training or probes."""
        from .cluster import preview_devices
        return preview_devices(self.policy, host="localhost", store_kind="file")

    def run(self, *, check: Callable | None = None) -> TrainingResult:
        """Decide again, train inline and return the original objects and final decision.

        Optional check(job, result) runs before a timing can enter history as
        successful. Return a finite JSON dictionary with quality_ok=True,
        available in result.report["check"]. Include the verification method
        in the workload identity. As with run_seeds, committed snapshots
        precede validation and are retained if a check fails.
        """
        if check is None:
            return self._run_inline()
        from ._training_series import run_checked
        return run_checked(self, check)

    def preview_seeds(self, seeds, *, start_missing: bool = False) -> list[dict]:
        """Read the current decisions for a series without running any member.

        Uses the same checkpoint and timing keys as run_seeds. Later decisions
        do not anticipate history, device state or load changes during execution.
        """
        from ._training_series import _plans
        return [dict(seed=p.job.seed, preview=p.preview()) for p in _plans(self, seeds, start_missing)]

    def run_seeds(self, seeds, *, check: Callable, start_missing: bool = False) -> list[dict]:
        """Run independent seeds in order, sharing imports but no training state.

        Supply a nonempty list or tuple of unsigned 64-bit seeds with distinct
        low 32 bits. Each replaces job.seed. The input callback still controls
        its own data order. check(job, result) runs before a successful timing
        can be recorded. Return a finite JSON dictionary with quality_ok=True.
        The first error stops the series. Do not keep references to the model
        or mutate shared state. Only compact metrics and decisions are returned.

        Timings include check. Use a workload identifying that check. History
        and calibration keys distinguish first and subsequent jobs, separate
        from run(). A later job may still be the first user of a device.
        Each seed has its own checkpoint namespace. Resume revalidates even
        completed seeds. By default every requested seed must have a snapshot.
        Set start_missing=True on resume to start an uncommitted suffix using
        the plan's automatic policy after at least one saved seed.
        """
        from ._training_series import run_seeds
        return run_seeds(self, seeds, check, start_missing)

    def _run_inline(self, verify=None):
        return _run_inline(self.job, self.policy, "localhost", verify)


def _run_inline(job, policy, host, verify):
    from .cluster import launch

    dist = require_torch().distributed
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not include distributed Store support")
    result = None

    def train(ctx):
        nonlocal result
        result = job.run(ctx)
        if verify is not None:
            verify(result)

    # An isolated store per call avoids shared ports and stale rendezvous keys.
    with TemporaryDirectory(prefix="forest-p-local-") as folder:
        store = dist.FileStore(str(Path(folder) / "store"), -1)
        try:
            membership = launch(train, prefix="local", host=host, store=store, device_selection=policy)
        finally:
            del store
    if result is None:
        raise RuntimeError("Local training finished without an inline result")
    result.report["device_selection"] = membership.selection
    return result
