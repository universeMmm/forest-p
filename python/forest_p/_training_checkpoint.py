"""Immutable TrainingJob snapshots. The optimizer owner alone needs disk access."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time


_NAME = re.compile(r"([0-9]{20})-[0-9]{20}-([a-f0-9]{64})\.pt")


@dataclass(frozen=True)
class Checkpoints:
    """Save every interval batches and at completion, before validation.

    Use trusted inputs on a local filesystem. Rank zero takes a nonblocking
    writer lock per workload from checkpoint admission through validation.
    A second cooperating writer fails without training or publishing. Keep
    the namespace in place while a job is active. Include the data order,
    model configuration and optimizer/scheduler settings in workload. Rank zero
    needs a local directory with atomic hard links. Generations are immutable
    and retained until the user removes them. resume=True requires an existing,
    compatible snapshot. Multi-worker jobs require dynamic=False. By default
    every rank must match. allow_shrink=True permits restarting with an exact
    prefix of the old ranks. This preserves the data cursor and surviving RNGs,
    not the original floating-point reduction order or dropout trajectory.
    Use a new launch prefix for every restart.
    Non-finite parameters and optimizer state cannot be committed. On resume,
    generations with unsafe values are skipped like damaged files.
    omit_frozen=True excludes frozen parameters, including tied names. It
    requires a verified frozen_base and the same local base at every restart.
    """

    directory: str | os.PathLike
    workload: str
    interval: int = 1
    resume: bool = False
    allow_shrink: bool = False
    omit_frozen: bool = False

    def __post_init__(self):
        if not isinstance(self.workload, str) or not self.workload.strip():
            raise ValueError("workload must identify the training data and configuration")
        if not isinstance(self.directory, (str, os.PathLike)) or not str(self.directory).strip():
            raise ValueError("directory must be a path")
        if type(self.interval) is not int or self.interval < 1:
            raise ValueError("interval must be a positive integer")
        if type(self.resume) is not bool:
            raise ValueError("resume must be a boolean")
        if type(self.allow_shrink) is not bool or (self.allow_shrink and not self.resume):
            raise ValueError("allow_shrink must be a boolean and requires resume=True when enabled")
        if type(self.omit_frozen) is not bool:
            raise ValueError("omit_frozen must be a boolean")

    @property
    def folder(self):
        return Path(self.directory) / ("forest-p-v1-" + sha256(self.workload.encode()).hexdigest())


class _RootResume(Checkpoints):
    """Additional admission checks for the explicit single-root entry point."""

    @classmethod
    def prepare(cls, spec):
        # Bind the path before calling any user factory that could change cwd.
        request = cls(Path(spec.directory).absolute(), spec.workload, interval=spec.interval,
                      resume=True, allow_shrink=True, omit_frozen=spec.omit_frozen)
        request.check_directory()
        return request

    def check_directory(self):
        if self.directory.is_symlink() or self.folder.is_symlink():
            raise ValueError("Checkpoint directory and namespace cannot be symlinks")
        if os.path.lexists(self.directory / ".forest-p-ssh.json"):
            raise ValueError("Use the original SSH controller for a supervised checkpoint directory")
        if not self.folder.is_dir():
            raise ValueError("No intact checkpoint found for this workload")


def _check_topology(data, *, root_only):
    """Validate every original rank, including those omitted by the prefix check."""
    saved = data["config"]
    current = saved["topology"]
    original = data.get("initial_topology", current)
    settings = saved["rank_settings"]
    if (type(original) is not list or len(original) < (2 if root_only else 1)
            or type(current) is not list or not current or current != original[:len(current)]
            or len(original) > 1 and saved["dynamic"]
            or type(settings) is not list or len(settings) != len(current)
            or type(data["rng"]) is not list or len(data["rng"]) != len(current)):
        raise ValueError("Expected a checkpoint with a valid topology prefix and rank settings")
    direct = not root_only and len(original) == 1 and type(original[0]) is str
    hosts, counts, accelerators = {}, {}, set()
    for rank in (() if direct else original):
        if type(rank) is not tuple or len(rank) != 4:
            raise ValueError("Invalid checkpoint topology")
        node, local, host, device = rank
        if (type(node) is not int or node < 0 or type(local) is not int or local != counts.get(node, 0)
                or type(host) is not str or not host.strip() or host != hosts.get(node, host)
                or type(device) is not str or not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", device)
                or (node, device) in accelerators):
            raise ValueError("Invalid checkpoint topology")
        hosts[node] = host
        counts[node] = local + 1
        if device != "cpu":
            accelerators.add((node, device))
    if (root_only and original[0][:2] != (0, 0) or len(set(hosts.values())) != len(hosts)
            or not direct and any(type(r[0]) is not int or type(r[1]) is not int for r in current)):
        raise ValueError("Invalid checkpoint topology or original root")
    for spec in settings:
        cap = spec["microbatch_size"]
        if (spec.keys() != {"torch", "microbatch_size"} or type(spec["torch"]) is not str
                or not spec["torch"].strip() or cap is not None and (type(cap) is not int or cap < 1)):
            raise ValueError("Invalid checkpoint rank settings")
    return len(original), len(current)


def _check_history(data, batch_size, normalization, *, root_only=False):
    from .hybrid import _allocate

    try:
        width, active = _check_topology(data, root_only=root_only)
        history = data["history"]
        if type(history) is not list or len(history[0]["allocations"]) != width:
            raise ValueError("Checkpoint history does not start with the original topology")
        for i, row in enumerate(history):
            counts = row["allocations"]
            # A committed prefix may contain several shrink events, but its
            # width never increases. Fixed partitions rotate by global step.
            if (type(row) is not dict or type(row["step"]) is not int or row["step"] != i + 1
                    or type(counts) is not list or not active <= len(counts) <= width
                    or any(type(n) is not int for n in counts)
                    or counts != _allocate(batch_size, [1.] * len(counts), i)):
                raise ValueError("Invalid checkpoint history or retired rank reappeared")
            width = len(counts)
            tokens, loss = row.get("valid_tokens", 1), row["loss"]
            if (("valid_tokens" in row) != (normalization == "tokens") or type(tokens) is not int or tokens < 0
                    or (loss is None) != (tokens == 0)
                    or (tokens and (type(loss) not in (float, int) or not math.isfinite(loss)))):
                raise ValueError("Invalid checkpoint loss or token history")
        if width != active:
            raise ValueError("Checkpoint history does not end with the saved topology")
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed checkpoint topology or history") from exc


def _skipped(counts, reason):
    if counts is not None:
        counts[reason] = counts.get(reason, 0) + 1


def _check_buffers(model, data):
    # Loading only the supplied keys would silently keep a new buffer's
    # initial value. Let alias names in state_dict follow PyTorch semantics.
    buffers = dict(model.named_buffers())
    expected = buffers.keys() - model.state_dict().keys()
    stored = data["nonpersistent"]
    if type(stored) is not dict or stored.keys() != expected:
        raise ValueError("Checkpoint nonpersistent buffer names differ")
    for name, value in stored.items():
        target = buffers[name]
        if (getattr(value, "shape", None) != target.shape or value.dtype != target.dtype
                or value.layout != target.layout):
            raise ValueError("Checkpoint nonpersistent buffer shape or dtype differs")


def _digest(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _NonFiniteCheckpoint(ValueError):
    pass


def _check_values(torch, value, label):
    if isinstance(value, dict):
        for item in value.values():
            _check_values(torch, item, label)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_values(torch, item, label)
    elif isinstance(value, torch.Tensor):
        if not value.numel() or not (value.is_floating_point() or value.is_complex()):
            return
        if value.layout == torch.sparse_coo:
            value = value.coalesce().values()
        elif value.layout != torch.strided:
            value = value.values()
        if value.is_complex():
            value = torch.view_as_real(value.resolve_conj())
        if not value.numel():
            return
        # Avoid materializing a mask as big as the embedding table for the
        # serialized CPU state. Optimizer reload can also cast to a device.
        if value.element_size() == 1:
            value = value.float()
        if value.device.type == "cpu":
            finite = all(math.isfinite(v.item()) for v in torch.aminmax(value))
        else:
            finite = torch.isfinite(value).all().item()
        if not finite:
            raise _NonFiniteCheckpoint(f"Non-finite checkpoint {label}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise _NonFiniteCheckpoint(f"Non-finite checkpoint {label}")


def _check_snapshot(torch, data):
    # Buffers (e.g. causal masks) and schedulers can use infinite sentinels.
    for name, *_ in data["schema"]["params"]:
        if name in data["model"]:
            _check_values(torch, data["model"][name], f"parameter {name}")
    _check_values(torch, data["optimizer"], "optimizer state")


def _publish(torch, folder, state):
    output = tempfile.NamedTemporaryFile(dir=folder, prefix=".pending-", delete=False)
    staging = Path(output.name)
    try:
        with output:
            torch.save(state, output)
            output.flush()
            os.fsync(output.fileno())
        # Reject unsupported user state before it can become the newest generation.
        # A validation error can keep the loaded tensors alive in its traceback.
        # On Windows a live file mapping can prevent removal of the staging file.
        _check_snapshot(torch, torch.load(staging, map_location="cpu", weights_only=True,
                                          mmap=sys.platform != "win32"))
        name = f"{state['cursor']:020d}-{time.time_ns():020d}-{_digest(staging)}.pt"
        os.link(staging, folder / name)  # Atomic publication, never replaces a destination.
        if os.name == "posix":
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    except BaseException:
        # Do not mask the reason publication failed if cleanup also fails.
        try:
            staging.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    staging.unlink(missing_ok=True)
    return name


def _random_state(torch, device):
    state = dict(python=random.getstate(), cpu=torch.get_rng_state())
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        name, keys, *rest = numpy.random.get_state()
        state["numpy"] = (name, keys.tolist(), *rest)
    return state


def _restore_random(torch, device, state):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])
    if "numpy" in state:
        import numpy
        numpy.random.set_state(state["numpy"])


def _kind(value):
    return type(value).__module__, type(value).__qualname__


def _aliases(model):
    from ._frozen_base import _bindings
    params, buffers = list(model.parameters()), list(model.buffers())
    bindings = _bindings(model, params, buffers)
    if len(bindings[0]) > len(params) or len(bindings[1]) > len(buffers):
        return bindings


def _schema(model, optimizer, scheduler):
    names = {id(p): name for name, p in model.named_parameters()}
    schema = dict(modules=[(name, _kind(m), m.training) for name, m in model.named_modules()],
                  params=[(name, tuple(t.shape), str(t.dtype), t.requires_grad)
                          for name, t in model.named_parameters(remove_duplicate=False)],
                  buffers=[(name, tuple(t.shape), str(t.dtype)) for name, t in model.named_buffers()],
                  optimizer=_kind(optimizer), scheduler=_kind(scheduler),
                  groups=[[names[id(p)] for p in group["params"]] for group in optimizer.param_groups])
    # strict=True checks key names but can silently overwrite a different
    # parameter if a tied name now points elsewhere. Plain schemas stay valid.
    aliases = _aliases(model)
    if aliases is not None:
        schema["aliases"] = aliases
    return schema


def _configuration(job, topology):
    spec = job.checkpoints
    config = dict(version=1, key=sha256(spec.workload.encode()).hexdigest(), topology=topology,
                  batch_size=job.batch_size, seed=job.seed, dynamic=job.dynamic,
                  normalization=job.normalization, frozen_base=job.frozen_base)
    if spec.omit_frozen:
        config["omit_frozen"] = True
    if job.step_classes:
        config["step_classes_sha256"] = job._plan_digest
    return config


def _local_settings(job, torch):
    return dict(torch=str(torch.__version__), microbatch_size=job.microbatch_size)


@contextmanager
def _writer_lock(folder):
    """Reserve this local namespace until the owning TrainingJob exits."""
    if os.name == "nt":
        # Windows removes the exclusive reservation on last handle close,
        # including process termination. Never unlink a competing writer's file.
        try:
            fd = os.open(folder / ".writer", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_TEMPORARY, 0o600)
        except FileExistsError as exc:
            raise RuntimeError(f"Checkpoint writer already active in {folder}") from exc
        try:
            yield
        finally:
            os.close(fd)
    else:
        import fcntl

        # Lock the existing directory inode. Replacing a separate lock file
        # could let two writers acquire locks on different inodes.
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Checkpoint writer already active in {folder}") from exc
            owner = os.getpid()
            try:
                yield
            finally:
                # DataLoader workers forked during training may retain a copy.
                if os.getpid() == owner:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _generations(spec, *, writer=None):
    folder = spec.folder
    if folder.is_symlink():
        raise ValueError("Checkpoint namespace cannot be a symlink")
    if spec.resume:
        if not folder.is_dir():
            raise ValueError("No intact checkpoint found for this workload")
    else:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if writer is not None:
        writer.enter_context(_writer_lock(folder))
    return sorted((p for p in folder.iterdir() if _NAME.fullmatch(p.name)), reverse=True)


def _read_generation(torch, path, steps, *, preview=False):
    cursor, expected = _NAME.fullmatch(path.name).groups()
    if path.is_symlink() or not path.is_file() or _digest(path) != expected:
        return None
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=preview and sys.platform != "win32")
    if (type(data["cursor"]) is not int or data["cursor"] != int(cursor) or not 0 < data["cursor"] <= steps
            or len(data["history"]) != data["cursor"]):
        raise ValueError("Checkpoint cursor or training configuration differs")
    return data


def _resume_group(job, pool, *, skipped=None):
    """Route a local restart without running probes or constructing the model.

    The cursor is a hint. The worker rechecks the generation and validates
    the model, optimizer (including cast overflow), scheduler and frozen base.
    """
    from ._optional import require_torch

    spec = job.checkpoints
    if pool.num_nodes != 1 or spec is None or not spec.resume or spec.allow_shrink:
        raise ValueError("Automatic checkpoint routing requires a single host and an unchanged topology")
    torch = require_torch()
    invalid = None
    for path in _generations(spec):
        data = _read_generation(torch, path, job.steps, preview=True)
        if data is None:
            _skipped(skipped, "integrity")
            continue
        topology = data["config"]["topology"]
        if not topology or any(type(r) is not tuple or len(r) != 4 for r in topology):
            raise ValueError("A local cluster checkpoint topology is required")
        # The saved local ranks are compacted by _subset. Match host and
        # device in registration order, then reproduce those compact ranks.
        # Never guess which identical CPU worker was selected from a larger set.
        names = {r[3] for r in topology}
        members = [m for m in pool.ranks if m.device in names]
        offered = [(m.node_rank, i, m.host, m.device) for i, m in enumerate(members)]
        if offered != topology:
            raise ValueError("Checkpoint topology is unavailable or ambiguous on this host")
        expected = _configuration(job, offered)
        expected["rank_settings"] = [_local_settings(job, torch)] * len(members)
        if data["config"] != expected:
            raise ValueError("Checkpoint training configuration differs")
        _check_history(data, job.batch_size, job.normalization)
        try:
            _check_snapshot(torch, data)
        except _NonFiniteCheckpoint as exc:
            _skipped(skipped, "nonfinite")
            invalid = str(exc)
            del data
            continue
        return tuple(m.rank for m in members), data["cursor"]
    if invalid:
        raise _NonFiniteCheckpoint(f"No intact checkpoint found for this workload. {invalid}")
    raise ValueError("No intact checkpoint found for this workload")


class CheckpointSession:
    """Restore on rank zero before HybridTrainer synchronizes the initial model."""

    def __init__(self, job, ctx, torch, device, model, optimizer, scheduler, *, resources):
        if ctx is not None and ctx.world_size > 1 and job.dynamic:
            raise ValueError("Multi-worker checkpoints require dynamic=False to replay sample partitions")
        self.spec, self.ctx, self.torch, self.device = job.checkpoints, ctx, torch, device
        self.rank = ctx.rank if ctx is not None else 0
        self.prefix = f"checkpoints/{ctx._trainers}" if ctx is not None else ""
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        topology = [(r.node_rank, r.local_rank, r.host, r.device) for r in ctx.devices] if ctx else [str(device)]
        self.config = _configuration(job, topology)
        self.omitted = set()
        if self.spec.omit_frozen:
            self.omitted = {name for name, p in model.named_parameters(remove_duplicate=False) if not p.requires_grad}
        self.steps = job.steps
        self.restored_base = None
        admission = dict(**self.config, steps=job.steps, interval=self.spec.interval, resume=self.spec.resume,
                         aliases=_aliases(model), allow_shrink=self.spec.allow_shrink)
        # Different hosts may use different PyTorch wheels and microbatch caps.
        local = _local_settings(job, torch)
        self.progress = self._exchange("start", (admission, local), lambda rows: self._start(rows, resources))
        self.cursor = self.progress["cursor"] if self.progress else 0
        self.latest = self.progress["name"] if self.progress else None
        self.skipped = self.progress["skipped"] if self.progress else {}
        self.commits = 0
        self.initial_topology = self.progress["initial_topology"] if self.progress else topology

    def _compatible(self, saved):
        if saved == self.config:
            return True
        count = len(self.config["topology"])
        if (not self.spec.allow_shrink or self.ctx is None or self.config["dynamic"]
                or count >= len(saved["topology"])):
            return False
        # Only trailing ranks can disappear. Never transplant state across
        # roots, renamed hosts, reordered devices, or changed microbatch caps.
        return dict(saved, topology=saved["topology"][:count],
                    rank_settings=saved["rank_settings"][:count]) == self.config

    def _exchange(self, phase, value, combine):
        """Agree on startup or commit before any worker advances its data cursor."""
        if self.ctx is None or self.ctx.world_size == 1:
            return combine([value])
        store, count = self.ctx.store, self.ctx.world_size
        stem = f"{self.prefix}/{phase}"
        torch = self.torch

        def encode(item):
            data = BytesIO()
            torch.save(item, data)
            return data.getvalue()

        def read(key):
            return torch.load(BytesIO(store.get(key)), map_location="cpu", weights_only=True)

        if self.rank:
            store.set(f"{stem}/{self.rank}", encode(value))
            result = read(stem)
            if store.add(stem + "/acks", 1) == count - 1:
                store.delete_key(stem)
                store.delete_key(stem + "/acks")
        else:
            try:
                values = [value]
                for rank in range(1, count):
                    key = f"{stem}/{rank}"
                    values.append(read(key))
                    store.delete_key(key)
                result = dict(value=combine(values))
            except Exception as exc:
                result = dict(error=f"{type(exc).__name__}: {exc}")
            store.set(stem, encode(result))
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["value"]

    def _start(self, admissions, resources):
        if any(config != admissions[0][0] for config, _ in admissions):
            raise ValueError("Ranks disagree on checkpoint settings")
        self.config["rank_settings"] = [local for _, local in admissions]
        # Resolve relative paths once so callbacks changing the working directory
        # cannot direct later commits outside the locked namespace.
        self.spec = replace(self.spec, directory=Path(self.spec.directory).absolute())
        files = _generations(self.spec, writer=resources)
        if isinstance(self.spec, _RootResume):
            self.spec.check_directory()
        if not self.spec.resume:
            if files:
                raise FileExistsError("Checkpoints already exist. Use resume=True or a new workload key")
            return None
        invalid, skipped = None, {}
        for path in files:
            data = _read_generation(self.torch, path, self.steps)
            if data is None:
                _skipped(skipped, "integrity")
                continue
            if (not self._compatible(data["config"])
                    or data["schema"] != _schema(self.model, self.optimizer, self.scheduler)):
                raise ValueError("Checkpoint topology, model, optimizer or training configuration differs")
            _check_history(data, self.config["batch_size"], self.config["normalization"],
                           root_only=isinstance(self.spec, _RootResume))
            _check_buffers(self.model, data)
            try:
                _check_snapshot(self.torch, data)
            except _NonFiniteCheckpoint as exc:
                _skipped(skipped, "nonfinite")
                invalid = str(exc)
                del data
                continue
            if self.config["frozen_base"]:
                from ._frozen_base import FrozenBase
                verified = FrozenBase(self.model, self.optimizer)
                if verified.fingerprint != data["base_fingerprint"]:
                    raise ValueError("Frozen base mismatch with saved checkpoint")
            if self.omitted:
                # Check before copying, so a malformed compact snapshot
                # cannot write any of the verified local base tensors.
                expected = self.model.state_dict().keys() - self.omitted
                if expected != data["model"].keys():
                    raise ValueError("Compact checkpoint state keys differ")
                missing, unexpected = self.model.load_state_dict(data["model"], strict=False)
                if set(missing) != self.omitted or unexpected:
                    raise ValueError("Compact checkpoint must omit exactly the frozen parameters")
            else:
                self.model.load_state_dict(data["model"], strict=True)
            buffers = dict(self.model.named_buffers())
            with self.torch.no_grad():
                for name, value in data["nonpersistent"].items():
                    buffers[name].copy_(value)
            self.optimizer.load_state_dict(data["optimizer"])
            # PyTorch can cast finite FP32 moments to FP16 while loading.
            # Do not advance the cursor or broadcast this state if it overflowed.
            try:
                _check_values(self.torch, self.optimizer.state, "optimizer state after reload")
            except _NonFiniteCheckpoint as exc:
                _skipped(skipped, "cast_overflow")
                invalid = str(exc)
                del data
                continue
            if self.scheduler is not None:
                self.scheduler.load_state_dict(data["scheduler"])
            if self.config["frozen_base"]:
                # Model, optimizer and scheduler load hooks can all mutate the
                # base. Compact snapshots must never write it. Full snapshots
                # replace its values, so verify the actual restored bytes.
                if self.omitted:
                    verified.check_model(self.model, self.optimizer)
                else:
                    verified = FrozenBase(self.model, self.optimizer)
                    if verified.fingerprint != data["base_fingerprint"]:
                        raise ValueError("Frozen base mismatch after checkpoint restore")
                if data["schema"] != _schema(self.model, self.optimizer, self.scheduler):
                    raise ValueError("Frozen base checkpoint schema changed during restore")
                # Local to this coordinator and this restore. Never serialize
                # or transfer a tensor-version guard to another worker.
                self.restored_base = verified
            count = len(self.config["topology"])
            return dict(name=path.name, cursor=data["cursor"], history=data["history"], rng=data["rng"][:count],
                        skipped=skipped,
                        initial_topology=data.get("initial_topology", data["config"]["topology"]))
        if invalid:
            raise _NonFiniteCheckpoint(f"No intact checkpoint found for this workload. {invalid}")
        raise ValueError("No intact checkpoint found for this workload")

    def restore_progress(self, trainer):
        if self.progress is None:
            return
        # HybridTrainer uses the history length to rotate remainder rows in a
        # fixed schedule. Restore the cursor as well as its cumulative report.
        history = self.progress["history"]
        trainer._history = history
        trainer._totals = [sum(row["allocations"][r] for row in history) for r in range(trainer.world_size)]
        trainer._changes = sum(a["allocations"] != b["allocations"] for a, b in zip(history, history[1:]))
        _restore_random(self.torch, self.device, self.progress["rng"][self.rank])
        self.progress = None

    def commit(self, trainer, cursor):
        if cursor % self.spec.interval and cursor != self.steps:
            return

        def write(states):
            weights = self.model.state_dict()
            for name in self.omitted:
                del weights[name]
            extra = {k: v for k, v in self.model.named_buffers() if k not in weights}
            state = dict(config=self.config, cursor=cursor, history=trainer.report()["history"], rng=states,
                         initial_topology=self.initial_topology,
                         schema=_schema(self.model, self.optimizer, self.scheduler), model=weights,
                         nonpersistent=extra, optimizer=self.optimizer.state_dict(),
                         scheduler=self.scheduler.state_dict() if self.scheduler is not None else None)
            if self.config["frozen_base"]:
                # A scheduler step or a state_dict hook can run after the
                # trainer's last check. Reject changes before publishing.
                trainer._frozen_base.check_model(self.model, self.optimizer)
                state["base_fingerprint"] = trainer._frozen_base.fingerprint
            return _publish(self.torch, self.spec.folder, state)

        self.latest = self._exchange(str(cursor), _random_state(self.torch, self.device), write)
        self.commits += 1
