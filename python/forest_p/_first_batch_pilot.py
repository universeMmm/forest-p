"""Bounded control exchange for calibrating a supported first training batch."""

from dataclasses import dataclass
from datetime import timedelta
import json
import math
import secrets
import time


CAPABILITY = "first_batch_pilot_v1"
RANGES = "first_batch_pilot_ranges_v1"
PILOT_ROWS = 128
CAPS = (16, 8, 4, 4)
DUAL_CAPS = (8, 4, 8, 4)
_WORLD = len(CAPS)
_STAGES = ("preflight", "decision")
_CONTROL_TIMEOUT = timedelta(seconds=20)
_ERROR_ACK_TIMEOUT = timedelta(milliseconds=250)
_MAX_CONTROL = 4096
_MAX_INT = (1 << 63) - 1
_ERRORS = frozenset({
    "invalid_session", "invalid_input", "invalid_control", "invalid_allocation",
    "invalid_range", "invalid_loss", "callback_failed", "gradient_failed",
    "control_timeout", "store_failure",
})
_PREFLIGHT_FIELDS = frozenset({
    "stage", "rank", "total", "ordinary", "cap", "length", "expected",
    "pilot_rows", "expected_caps", "compatible",
})


class PilotError(RuntimeError):
    def __init__(self, stage, rank, code):
        self.stage = stage
        self.rank = rank
        self.code = code
        super().__init__(f"First-batch calibration {stage} failed at rank {rank} ({code})")


@dataclass(frozen=True)
class PilotOutcome:
    note: dict
    counts: tuple | None = None
    proof: list | None = None
    widths: tuple = ()
    loss: float = 0.
    seconds: float = 0.
    team_changed: bool = False


def new_session():
    return secrets.token_hex(16)


def valid_session(value):
    return (type(value) is str and len(value) == 32
            and all(ch in "0123456789abcdef" for ch in value))


def _keys(prefix, session, stage):
    base = f"{prefix}/0/pilot-v1/{session}/{stage}"
    return tuple(f"{base}/{rank}" for rank in range(_WORLD)), f"{base}/result"


def _delete(store, keys):
    for key in keys:
        try:
            store.delete_key(key)
        except (AttributeError, RuntimeError, OSError, NotImplementedError):
            return


def retire(trainer, session, *, all_acknowledged):
    """Retire successful control rounds after all ranks apply the grouped result."""
    if all_acknowledged and trainer.rank == 0 and valid_session(session):
        for stage in _STAGES:
            keys, result = _keys(trainer.prefix, session, stage)
            _delete(trainer.store, (*keys, result))


def _bounded_int(value, minimum=0):
    return type(value) is int and minimum <= value <= _MAX_INT


def _valid_counts(counts, total, minimum=0):
    return (type(counts) in (list, tuple) and len(counts) == _WORLD
            and all(_bounded_int(n, minimum) for n in counts) and sum(counts) == total)


def _time(value):
    return value if type(value) in (int, float) and 0 < value <= 86_400 else None


def _encode(message):
    value = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(value) > _MAX_CONTROL:
        raise ValueError("Oversized first-batch control")
    return value


def _object(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("Duplicate first-batch control field")
    return value


def _read(value, stage, rank):
    try:
        if type(value) is not bytes or len(value) > _MAX_CONTROL:
            raise ValueError
        message = json.loads(value, object_pairs_hook=_object)
        if type(message) is not dict or message.get("stage") != stage:
            raise ValueError
        return message
    except (ValueError, RecursionError):
        raise PilotError(stage, rank, "invalid_control") from None


def _wire_error(message, stage, rank=None):
    source = message.get("rank")
    code = message.get("error")
    fields = {"stage", "rank", "error"} if rank is not None else {"stage", "rank", "error", "ack"}
    if (set(message) != fields or (rank is None and type(message.get("ack")) is not bool)
            or type(source) is not int
            or not 0 <= source < _WORLD or (rank is not None and source != rank)
            or type(code) is not str or code not in _ERRORS):
        raise PilotError(stage, 0 if rank is None else rank, "invalid_control")
    return PilotError(stage, source, code)


def _control_timeout(store, maximum):
    timeout = getattr(store, "timeout", maximum)
    return min(timeout, maximum) if isinstance(timeout, timedelta) and timeout > timedelta() else maximum


def _round(trainer, session, stage, local, decide):
    store, rank = trainer.store, trainer.rank
    keys, result_key = _keys(trainer.prefix, session, stage)
    try:
        timeout = _control_timeout(store, _CONTROL_TIMEOUT)
        store.set(keys[rank], _encode({"stage": stage, "rank": rank, **local}))
    except (ValueError, RuntimeError, OSError):
        raise PilotError(stage, rank, "store_failure") from None
    if rank != 0:
        try:
            store.wait([result_key], timeout)
        except (RuntimeError, OSError):
            raise PilotError(stage, rank, "control_timeout") from None
        try:
            result = _read(store.get(result_key), stage, rank)
        except (RuntimeError, OSError) as error:
            if isinstance(error, PilotError):
                raise
            raise PilotError(stage, rank, "store_failure") from None
        if "error" in result:
            error = _wire_error(result, stage)
            if result["ack"]:
                try:
                    store.set(f"{result_key}-seen-{rank}", b"1")
                except (RuntimeError, OSError):
                    pass
            raise error
        return result

    seen_keys = tuple(f"{result_key}-seen-{peer}" for peer in range(1, _WORLD))
    collected = False
    failure = None
    try:
        store.wait(list(keys), timeout)
    except (RuntimeError, OSError):
        failure = PilotError(stage, 0, "control_timeout")
    if failure is None:
        try:
            bodies = store.multi_get(list(keys))
            if len(bodies) != _WORLD:
                raise PilotError(stage, 0, "invalid_control")
            collected = True
            inputs = [_read(body, stage, peer) for peer, body in enumerate(bodies)]
            for peer, item in enumerate(inputs):
                if type(item.get("rank")) is not int or item["rank"] != peer:
                    raise PilotError(stage, peer, "invalid_control")
                if "error" in item:
                    raise _wire_error(item, stage, peer)
            result = {"stage": stage, **decide(inputs)}
        except PilotError as error:
            failure = error
        except (RuntimeError, OSError):
            failure = PilotError(stage, 0, "store_failure")
    if failure is not None:
        result = {"stage": stage, "rank": failure.rank, "error": failure.code, "ack": collected}
    try:
        store.set(result_key, _encode(result))
    except (ValueError, RuntimeError, OSError):
        raise PilotError(stage, 0, "store_failure") from None
    if failure is not None:
        if collected:
            # All inputs have been read. Keep the outcome for any peer that
            # does not acknowledge it before the short error-only deadline.
            _delete(store, keys)
            if stage == "decision":
                previous, previous_result = _keys(trainer.prefix, session, "preflight")
                _delete(store, (*previous, previous_result))
            try:
                store.wait(list(seen_keys), min(timeout, _ERROR_ACK_TIMEOUT))
            except (RuntimeError, OSError):
                _delete(store, seen_keys)
            else:
                _delete(store, (*seen_keys, result_key))
        raise failure
    try:
        return _read(store.get(result_key), stage, rank)
    except PilotError:
        raise
    except (RuntimeError, OSError):
        raise PilotError(stage, rank, "store_failure") from None


def _compute_error(error):
    if (type(error) is PilotError and type(error.code) is str
            and error.code in ("invalid_loss", "invalid_range")):
        return error.code
    return "callback_failed"


def _proof(counts, pilot_rows):
    suffix = _WORLD * pilot_rows
    result = []
    for rank, count in enumerate(counts):
        end = suffix + count - pilot_rows
        result.append([rank * pilot_rows, (rank + 1) * pilot_rows, suffix, end])
        suffix = end
    return result


def _timestamp(timer):
    try:
        value = timer()
    except Exception:
        return None
    return value if type(value) in (float, int) and 0 <= value < math.inf else None


def _segment(trainer, compute_loss, start, stop, cap, total, timer, stage):
    if start == stop:
        return 0., 0., 0
    torch = trainer.torch
    trainer._sync()
    begin = _timestamp(timer)
    accumulated = None
    for first in range(start, stop, cap):
        last = min(first + cap, stop)
        loss = compute_loss(first, last)
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or loss.dtype != torch.float32:
            raise PilotError(stage, trainer.rank, "invalid_loss")
        contribution = loss * ((last - first) / total)
        if contribution.requires_grad:
            contribution.backward()
        value = contribution.detach()
        accumulated = value if accumulated is None else accumulated + value
    trainer._sync()
    end = _timestamp(timer)
    elapsed = end - begin if end is not None and begin is not None else None
    value = float(accumulated)
    if not math.isfinite(value):
        raise PilotError(stage, trainer.rank, "invalid_loss")
    return value, elapsed, stop - start


def _fp32_compatible(trainer):
    torch = trainer.torch
    if not trainer.dynamic or not all(p.dtype == torch.float32 for p in trainer._trainable):
        return False
    device = getattr(trainer, "device", None)
    kind = device.type if device is not None else "cpu"
    try:
        return not torch.is_autocast_enabled(kind)
    except TypeError:
        # Older PyTorch exposes separate CPU and CUDA queries.
        return not (torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled())


def run_pilot(trainer, ordinary, global_samples, compute_loss, microbatch_size, sequence_length,
              next_sequence_length, *, session, allocate, expected_caps=CAPS, expected_batch=8192,
              pilot_rows=PILOT_ROWS, timer=time.perf_counter):
    """Run inside step zero after all workers negotiate a fresh session."""
    rank, torch = trainer.rank, trainer.torch
    if (not valid_session(session) or type(rank) is not int or not 0 <= rank < _WORLD
            or trainer.world_size != _WORLD):
        raise PilotError("preflight", 0, "invalid_session")
    valid = (_bounded_int(global_samples) and _valid_counts(ordinary, global_samples)
             and all(n is None or type(n) is int and n >= 1
                     for n in (microbatch_size, sequence_length, next_sequence_length))
             and _bounded_int(expected_batch, 1) and _bounded_int(pilot_rows, 1)
             and pilot_rows <= PILOT_ROWS and expected_caps in (CAPS, DUAL_CAPS)
             and all(pilot_rows % cap == 0 for cap in expected_caps))
    local = {"error": "invalid_input"}
    if valid:
        local = dict(total=global_samples, ordinary=list(ordinary),
                     cap=microbatch_size if _bounded_int(microbatch_size, 1) else None,
                     length=sequence_length if _bounded_int(sequence_length, 1) else None,
                     expected=expected_batch, pilot_rows=pilot_rows,
                     expected_caps=list(expected_caps),
                     compatible=_fp32_compatible(trainer)
                     and (expected_batch != 8192 or trainer._groups == [[0, 1], [2, 3]]))

    def preflight(inputs):
        for peer, item in enumerate(inputs):
            if (set(item) != _PREFLIGHT_FIELDS or not _bounded_int(item["total"])
                    or not _valid_counts(item["ordinary"], item["total"])
                    or any(n is not None and not _bounded_int(n, 1) for n in (item["cap"], item["length"]))
                    or not _bounded_int(item["expected"], 1) or not _bounded_int(item["pilot_rows"], 1)
                    or type(item["expected_caps"]) is not list
                    or any(not _bounded_int(n, 1) for n in item["expected_caps"])
                    or type(item["compatible"]) is not bool):
                raise PilotError("preflight", peer, "invalid_control")
            if item["total"] != global_samples or item["ordinary"] != list(ordinary):
                raise PilotError("preflight", peer, "invalid_input")
        enabled = (global_samples == expected_batch and global_samples > _WORLD * pilot_rows
                   and _valid_counts(ordinary, global_samples, pilot_rows)
                   and [item["cap"] for item in inputs] == list(expected_caps)
                   and all(item["length"] == 8 and item["expected"] == expected_batch
                           and item["pilot_rows"] == pilot_rows
                           and item["expected_caps"] == list(expected_caps)
                           and item["compatible"] is True for item in inputs))
        return dict(enabled=enabled)

    started = time.perf_counter()
    agreement = _round(trainer, session, "preflight", local, preflight)
    preflight_s = time.perf_counter() - started
    if set(agreement) != {"stage", "enabled"} or type(agreement["enabled"]) is not bool:
        raise PilotError("preflight", rank, "invalid_control")
    if not agreement["enabled"]:
        return PilotOutcome(dict(mode="ordinary_preflight", preflight_seconds=preflight_s))

    first, last = rank * pilot_rows, (rank + 1) * pilot_rows
    threads = None
    try:
        trainer.model.zero_grad(set_to_none=True)
        if trainer._worker_cpu_budget is not None:
            trainer._worker_cpu_budget.before_compute()
        threads = torch.get_num_threads() if trainer._watch_cpu_threads else None
        pilot_loss, seconds, covered = _segment(
            trainer, compute_loss, first, last, microbatch_size, global_samples, timer, "decision")
        if covered != pilot_rows:
            raise PilotError("decision", rank, "invalid_range")
        pilot_seconds = _time(seconds)
        observed = pilot_seconds if threads is None or threads == torch.get_num_threads() else None
        offer = dict(pilot=[first, last], seconds=observed)
    except Exception as error:
        offer = {"error": _compute_error(error)}

    def decide(inputs):
        for peer, item in enumerate(inputs):
            interval = item.get("pilot")
            if (set(item) != {"stage", "rank", "pilot", "seconds"} or type(interval) is not list
                    or any(not _bounded_int(n) for n in interval)
                    or interval != [peer * pilot_rows, (peer + 1) * pilot_rows]
                    or (item["seconds"] is not None and _time(item["seconds"]) is None)):
                raise PilotError("decision", peer, "invalid_control")
        times = [item["seconds"] for item in inputs]
        if any(value is None for value in times):
            return dict(mode="ordinary_totals_with_pilot", counts=list(ordinary))
        shortest, remaining = min(times), global_samples - _WORLD * pilot_rows
        try:
            remainder = allocate(remaining, [shortest / value for value in times], 0)
        except Exception:
            raise PilotError("decision", 0, "invalid_allocation") from None
        if not _valid_counts(remainder, remaining):
            raise PilotError("decision", 0, "invalid_allocation")
        return dict(mode="measured_rate_suffix", counts=[pilot_rows + n for n in remainder])

    started = time.perf_counter()
    placement = _round(trainer, session, "decision", offer, decide)
    decision_s = time.perf_counter() - started
    mode, counts = placement.get("mode"), placement.get("counts")
    if (set(placement) != {"stage", "mode", "counts"} or type(counts) is not list
            or not _valid_counts(counts, global_samples, pilot_rows)
            or mode not in ("ordinary_totals_with_pilot", "measured_rate_suffix")
            or (mode == "ordinary_totals_with_pilot" and counts != list(ordinary))):
        raise PilotError("decision", rank, "invalid_allocation")
    proof = _proof(counts, pilot_rows)
    _, _, start, stop = proof[rank]
    try:
        suffix_loss, suffix_seconds, suffix_rows = _segment(
            trainer, compute_loss, start, stop, microbatch_size, global_samples, timer, "suffix")
    except Exception as error:
        raise PilotError("suffix", rank, _compute_error(error)) from None
    n = covered + suffix_rows
    if n != counts[rank]:
        raise PilotError("suffix", rank, "invalid_range")
    scale = global_samples / n
    try:
        with torch.no_grad():
            for parameter in trainer._trainable:
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
    except Exception:
        raise PilotError("suffix", rank, "gradient_failed") from None
    loss = (pilot_loss + suffix_loss) * scale
    if not math.isfinite(loss):
        raise PilotError("suffix", rank, "invalid_loss")
    suffix_seconds = _time(suffix_seconds)
    seconds = (pilot_seconds + (suffix_seconds or 0.)
               if pilot_seconds is not None and (suffix_seconds is not None or suffix_rows == 0) else 0.)
    changed = False
    if threads is not None:
        changed = threads != torch.get_num_threads() or trainer._last_cpu_threads not in (None, threads)
        trainer._last_cpu_threads = threads
    widths = ()
    if trainer._warm_tail is not None:
        tail = suffix_rows % microbatch_size
        widths = (microbatch_size, tail) if tail else (microbatch_size,)
    note = dict(mode=mode, pilot_range=[first, last], suffix_range=[start, stop], counts=counts,
                ordinary_counts=list(ordinary), pilot_seconds=pilot_seconds, suffix_seconds=suffix_seconds,
                preflight_seconds=preflight_s, decision_seconds=decision_s,
                weights_by_segment=[covered / global_samples, suffix_rows / global_samples],
                sample_count=n, total_samples=global_samples, proof=proof[rank])
    return PilotOutcome(note, tuple(counts), proof, widths, loss, seconds, changed)
