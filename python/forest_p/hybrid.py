"""Synchronous sample-parallel training across CPU, MPS and CUDA via a PyTorch Store."""

import ctypes
import hashlib
import inspect
import json
import math
import os
import secrets
import sys
from contextlib import ExitStack, nullcontext, suppress
from datetime import timedelta
from functools import partial
from itertools import chain
from pathlib import Path
import struct
import time
import warnings
from copy import copy
from fractions import Fraction

from . import _automatic_training, _gradient_uplink, _host_signal, _uplink_dispatch, _warm_allocation
from . import _cpu_cap_rate, _history_partition
from . import _exact_group_gradient, _first_batch_pilot, _group_latency_balance, _host_initial_state, _stream_gradient
from . import _dual_wide, _wide_gradient, _wide_uplink
from ._exact_grant import ExactGrant, RECEIVER as _EXACT_RECEIVER, SENDER as _EXACT_SENDER
from ._group_gradient_prefetch import GroupGradientPrefetch
from ._group_weight_prefetch import GroupWeightPrefetch, MAX_WINDOW_CHUNKS as _MAX_WEIGHT_WINDOW_CHUNKS
from ._group_retire import BodyRetirement, control_frames, delete_frames
from ._optional import require_torch
from ._training_safety import check_finite_gradients, token_loss, total_tokens, training_mode
from ._receiver_budget import Read as _ReceiverRead, ReceiverBudget
from ._startup_link import (
    CAPABILITY as _STARTUP_CODEC, LIMIT as _STARTUP_LIMIT, ConstructorSample, StartupWeightLink,
)
from ._warm_tail import WarmTailPlanner
from ._weight_link import MIN_WEIGHT_BYTES as _MIN_WEIGHT_BYTES, WeightLink as _WeightLink
from . import _block_weight, _block_weight_link, _block_weight_policy, _quantized_weight, _rice_weight, _weight_link


_CHUNK = 1024 * 1024
_WEIGHT_WINDOW_CHUNKS = 4
_MAX_INLINE_VALUE = 4 * 1024 * 1024  # Entire Store value, including the tag and JSON.
_MAX_PAIR_SLOT_BYTES = 16 * _CHUNK
_PAIR_SLOT = "pair_slot_v1"
_PAIR_BYTES = "pair_bytes"
# Smallest full model state in the acceptance workload with a repeatable large-transfer gain.
_MIN_HOST_STATE_BYTES = 285_712
_UPLINK_SAMPLE = "uplink_sample_v1"
_UPLINK_PLAN = "uplink_plan_v1"
_UPLINK_COUNTS = "uplink_counts_v1"
_UPLINK_WAKE = "uplink_wake_v1"
_UPLINK_SHAPE = "uplink_shape_v1"
_ROOT_PAIR_GRADIENTS = "root_pair_gradients_v1"
_ROOT_PAIR_EXACT_WEIGHT = "root_pair_exact_weight_v2"
_ROOT_PAIR_WEIGHT_MIN_BYTES = 64 << 20
_HOST_BLOCK_WEIGHT = "host_block_weight_v1"
_HOST_INITIAL_BLOCK_WEIGHT = "host_initial_block_weight_v1"
_HOST_SHARED_BLOCK_WEIGHT = "host_shared_block_weight_v1"
_ROUTE_FEEDBACK = "route_feedback_v1"
_TOKEN_SUMS = "token_sums_v1"


def _root_pair_weight_offer(groups, layout, state, fp32, raw_bytes, *, approximate_weights, approximate_gradients,
                            requires_encoder):
    if (groups != [[0, 1], [2]] or layout is None or sys.byteorder != "little"
            or approximate_weights is not False or approximate_gradients is not False
            or not _uplink_dispatch.supported_size(raw_bytes) or raw_bytes <= _ROOT_PAIR_WEIGHT_MIN_BYTES
            or not all(value.dtype == fp32 for value in state)):
        return None
    size = sum(value.numel() * value.element_size() for value in state)
    if (_ROOT_PAIR_WEIGHT_MIN_BYTES < size <= _weight_link.ROOT_PAIR_MAX_WEIGHT_BYTES and size % 4 == 0
            and (not requires_encoder or _weight_link._optional_numpy() is not None)):
        return [layout, size, _weight_link._DELTA]


def _root_pair_weight_agreement(messages, kinds, offer, *, uplink, ack_protocol):
    return (uplink and ack_protocol == 1 and kinds == ["mps", "cpu", "cpu"] and offer is not None
            and all(header.get(_ROOT_PAIR_EXACT_WEIGHT) == offer and header.get("weight_protocol") == 3
                    for header, _ in messages))


def _create_operator_routing(device, parameter_ids, *, dynamic):
    if device.type in ("cuda", "mps") and not _automatic_training.static_dispatch:
        return _automatic_training.CollectiveRouting(device, parameter_ids, dynamic=dynamic)
    return None


def _cpu_capacity(threads):
    """Read a conservative upper bound on the cores the Linux CPU worker can use."""
    try:
        main_mask = os.sched_getaffinity(os.getpid())
        if not main_mask:
            return None
        if len(main_mask) >= threads:
            return threads
        # The main thread alone may be pinned while its operator pool is unrestricted.
        tids = set(os.listdir("/proc/self/task"))
        if not tids:
            return None
        allowed = set()
        for tid in tids:
            mask = os.sched_getaffinity(int(tid))
            if not mask:
                return None
            allowed.update(mask)
        if tids != set(os.listdir("/proc/self/task")):
            return None
        return min(threads, len(allowed))
    except (OSError, ValueError, AttributeError, NotImplementedError):
        return None


def _allocate(total, rates, step):
    """Largest-remainder allocation with a one-sample observation floor when possible."""
    lanes = len(rates)
    if total < lanes:
        return [int((rank - step) % lanes < total) for rank in range(lanes)]
    if lanes == 1:
        return [total]
    remaining = total - lanes
    if not remaining:
        return [1] * lanes

    weight = sum(rates)
    leftover = -1
    if total <= 2**53 and weight < math.inf:
        try:
            quotas = [remaining * r / weight for r in rates]
            counts = [1 + int(q) for q in quotas]
            leftover = total - sum(counts)
        except OverflowError:
            pass  # A finite rate times the sample count can still overflow.
    if not 0 <= leftover < lanes:
        # Preserve the exact integer budget when binary64 cannot represent the quotas.
        exact = [Fraction(rate) for rate in rates]
        weight = sum(exact)
        quotas = [remaining * rate / weight for rate in exact]
        counts = [1 + int(q) for q in quotas]
        leftover = total - sum(counts)
    if leftover:
        priority = sorted(range(lanes), key=lambda i: (-(quotas[i] % 1), (i - step) % lanes))
        for i in priority[:leftover]:
            counts[i] += 1
    return counts


def _weighted_loss(losses, counts, total):
    if not total:
        return None
    try:
        mean = sum(loss * count for loss, count in zip(losses, counts)) / total
    except OverflowError:
        pass
    else:
        if math.isfinite(mean):
            return mean
    # A weighted sum can overflow even when every local loss and the mean are finite.
    numerator = sum(Fraction(loss) * count for loss, count in zip(losses, counts) if count)
    return float(numerator / total)


def _snapshot(value):
    """Copy the containers in a training diagnostic, which otherwise contains only scalars."""
    kind = type(value)
    if kind is dict:
        return {key: _snapshot(child) for key, child in value.items()}
    if kind is list:
        return [_snapshot(child) for child in value]
    if kind is tuple:
        return tuple(_snapshot(child) for child in value)
    return value


def _align_pair(base, rates, caps):
    """Reduce partial microbatches while bounding the predicted slowest shard."""
    if not all(base) or not all(caps):
        return base

    def tails(counts):
        return sum(n % cap != 0 for n, cap in zip(counts, caps))

    def duration(counts):
        return max(n / rate for n, rate in zip(counts, rates))

    limit = 1.125 * duration(base)
    plan = base
    remaining = tails(plan)
    while remaining:
        best = None
        for i, cap in enumerate(caps):
            residue = plan[i] % cap
            if not residue:
                continue
            for change in (-residue, cap - residue):
                trial = plan.copy()
                trial[i] += change
                trial[1 - i] -= change
                distance = abs(trial[i] - base[i])
                if min(trial) < 1 or distance > min(caps):
                    continue
                partial = tails(trial)
                wall = duration(trial)
                if partial < remaining and wall <= limit:
                    score = (partial, wall, distance, i)
                    if best is None or score < best[0]:
                        best = score, trial
        if best is None:
            break
        score, plan = best
        remaining = score[0]
    return plan


def _cold_counts(base, caps, cpu, *, fill_tail=False):
    """Seed the first sufficiently large local CPU/GPU batch using the advertised capacities."""
    total = sum(base)
    if None in caps or caps[1 - cpu] <= caps[cpu]:
        return base
    balanced_caps = fill_tail and caps[1 - cpu] <= 4 * caps[cpu] and total >= 2 * sum(caps)
    if not balanced_caps and total < 4 * sum(caps):
        return base
    cpu_cap = caps[cpu]
    gpu_weight = min(caps[1 - cpu], 4 * cpu_cap)
    weight = cpu_cap + gpu_weight
    cpu_samples = (2 * total * cpu_cap + weight) // (2 * weight)
    if balanced_caps:
        gpu_samples = total - cpu_samples
        extra = -gpu_samples % caps[1 - cpu]
        # Fill a GPU microbatch already required by the proportional plan
        # only when it removes a CPU call and raises GPU work by at most 1/8.
        if (0 < extra < cpu_samples and 8 * extra <= gpu_samples and
                (cpu_samples - extra - 1) // cpu_cap < (cpu_samples - 1) // cpu_cap):
            cpu_samples -= extra
    counts = base.copy()
    counts[cpu], counts[1 - cpu] = cpu_samples, total - cpu_samples
    return counts


def _tensor_bytes(tensor):
    cpu = tensor.detach().contiguous().cpu()
    return ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size()) if cpu.numel() else b""


def _from_readonly_buffer(torch, data, dtype):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The given buffer is not writable", UserWarning)
        return torch.frombuffer(data, dtype=dtype)


def _supports_large_inline(store, dist):
    """Honor an explicit provider contract; arbitrary wrappers can impose a smaller limit."""
    prefix_type = getattr(dist, "PrefixStore", None)
    while True:
        limit = inspect.getattr_static(store, "_forest_p_max_value_bytes", None)
        if limit is not None:
            return type(limit) is int and limit >= _MAX_INLINE_VALUE
        if type(store) is not prefix_type:
            break
        try:
            store = store.underlying_store
        except (AttributeError, RuntimeError):
            # Some c10d bindings cannot expose the wrapped provider.
            return False
    return type(store) in (getattr(dist, "TCPStore", None), getattr(dist, "FileStore", None),
                           getattr(dist, "HashStore", None))


def _native_tcp_connection(store, dist):
    """Accept only the native connection with TCPStore request ordering."""
    while type(store) is dist.PrefixStore:
        try:
            store = store.underlying_store
        except (AttributeError, RuntimeError):
            return False
    return type(store) is dist.TCPStore


def _pair_frame(pair, header, payload):
    if len(payload) < _CHUNK or "error" in header:
        return header, payload
    slot = pair.slots[pair.rank]
    if len(payload) > slot.size:
        return header, payload
    try:
        slot.buf[:len(payload)] = payload
    except (BufferError, MemoryError, OSError, TypeError, ValueError):
        # No Store notification has been sent. The original payload can still be used.
        return header, payload
    return {**header, _PAIR_BYTES: len(payload)}, b""


def _pair_payload(pair, header, data, sender, *, can_borrow=None):
    if _PAIR_BYTES not in header:
        return data
    size = header.pop(_PAIR_BYTES)
    slot = pair.slots[sender]
    if data or type(size) is not int or not _CHUNK <= size <= slot.size:
        raise ValueError("Invalid local pair payload length")
    # The caller must release a borrowed slot before publishing its response.
    if can_borrow is not None and can_borrow():
        return memoryview(slot.buf)[:size]
    return bytes(slot.buf[:size])


def _put(store, key, header, payload, *, on_unpublished=None):
    meta = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    prefix = struct.pack("<I", len(meta)) + meta
    if type(payload) is not bytes:
        if type(payload) is _block_weight_link.BlockPayload:
            return _put_weight_blocks(store, key, prefix, payload, on_unpublished=on_unpublished)
        # Keep the original byte concatenation semantics for other buffers.
        payload = b"" + payload
    prefix_size = len(prefix)
    frame_size = prefix_size + len(payload)
    if frame_size <= _CHUNK:
        store.set(key, b"".join((b"I", prefix, payload)))
        return 0
    count = (frame_size + _CHUNK - 1) // _CHUNK
    try:
        for i in range(count):
            start = i * _CHUNK
            stop = start + _CHUNK
            if start >= prefix_size:
                chunk = payload[start - prefix_size:stop - prefix_size]
            elif stop <= prefix_size:
                chunk = prefix[start:stop]
            else:
                chunk = prefix[start:] + payload[:stop - prefix_size]
            store.set(f"{key}/{i}", chunk)
    except Exception as exc:
        # The manifest has not been published, so no reader can consume these chunks.
        for attempted in range(i + 1):
            with suppress(Exception):
                store.delete_key(f"{key}/{attempted}")
        if on_unpublished is not None:
            return on_unpublished(exc)
        raise
    store.set(key, b"C" + struct.pack("<Q", count))
    return count


def _put_weight_blocks(store, key, prefix, payload, *, on_unpublished=None):
    """Publish the ordinary Store frame and release its compressed blocks."""
    size = len(prefix) + len(payload)
    try:
        chunks = payload.chunks(prefix, _CHUNK)
        if size <= _CHUNK:
            store.set(key, b"I" + next(chunks))
            return 0
        attempted = -1
        try:
            for attempted, chunk in enumerate(chunks):
                store.set(f"{key}/{attempted}", chunk)
        except Exception as exc:
            for index in range(attempted + 1):
                with suppress(Exception):
                    store.delete_key(f"{key}/{index}")
            if on_unpublished is not None:
                return on_unpublished(exc)
            raise
        count = attempted + 1
        store.set(key, b"C" + struct.pack("<Q", count))
        return count
    finally:
        payload.close()


def _put_coalesced(store, key, header, payload, *, on_unpublished=None):
    """Publish one bounded numeric payload using the existing inline envelope."""
    n = len(payload)
    if not _CHUNK <= n < _MAX_INLINE_VALUE or "error" in header:
        return _put(store, key, header, payload, on_unpublished=on_unpublished)
    meta = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    if 5 + len(meta) + n > _MAX_INLINE_VALUE:
        return _put(store, key, header, payload, on_unpublished=on_unpublished)
    store.set(key, b"".join((b"I", struct.pack("<I", len(meta)), meta, payload)))
    return 0


def _frame_header(data, offset=0):
    size, = struct.unpack_from("<I", data, offset)
    start = offset + 4
    end = start + size
    if end > len(data):
        raise ValueError("Truncated hybrid message")
    return json.loads(data[start:end]), end


def _get_weight_chunks(store, key, count, link, phase, size, batch_chunks=False, weight_prefetch=None,
                       weight_window_chunks=_WEIGHT_WINDOW_CHUNKS):
    seconds = 0.
    body_bytes = 0
    rice = isinstance(link, _rice_weight.RiceWeightLink)
    weight_link = isinstance(link, _WeightLink)
    bounded = rice or weight_link and link.bounds_weight_stream(size)
    rice_bounds = None

    def checked(index, chunk):
        nonlocal body_bytes
        length = len(chunk)
        if bounded and (not 0 < length <= _CHUNK or (index < count - 1 and length != _CHUNK)):
            raise ValueError("Invalid multipart weight chunk size")
        body_bytes += length
        return chunk

    def fetch(index):
        nonlocal seconds
        begin = time.perf_counter()
        chunk = store.get(f"{key}/{index}")
        seconds += time.perf_counter() - begin
        return checked(index, chunk)

    def window_keys(start, stop):
        return [f"{key}/{index}" for index in range(start, stop)]

    def remaining(ahead=None, width=_WEIGHT_WINDOW_CHUNKS):
        nonlocal seconds, batch_chunks
        for start in range(1, count, width):
            stop = min(start + width, count)
            window = ahead.take() if ahead is not None else None
            if window is None and batch_chunks and stop - start > 1:
                begin = time.perf_counter()
                try:
                    values = store.multi_get(window_keys(start, stop))
                except NotImplementedError:
                    batch_chunks = False
                else:
                    window = (values, time.perf_counter() - begin)
            if window is None:
                for index in range(start, stop):
                    yield fetch(index)
                continue
            values, elapsed = window
            del window
            seconds += elapsed
            if len(values) != stop - start:
                raise ValueError("Incomplete hybrid Store chunk window")
            for index in range(start, stop):
                checked(index, values[index - start])
            if ahead is not None and stop < count:
                ahead.start(window_keys(stop, min(stop + width, count)))
            yield from values
            # Drop the current window before consuming its one pending successor.
            del values

    first = fetch(0)
    complete_header = len(first) >= 4 and struct.unpack_from("<I", first)[0] <= len(first) - 4
    if bounded and not complete_header:
        raise ValueError("Incomplete header in first multipart weight chunk")
    if complete_header:
        header, end = _frame_header(first)
        if isinstance(header, dict) and "error" not in header:
            frame = header.get("weight_frame")
            if rice and isinstance(frame, dict) and frame.get("mode") == _rice_weight.MODE:
                minimum, maximum = link.multipart_bounds(phase, frame, size)
                rice_bounds = end + minimum, end + maximum
                if count * _CHUNK < rice_bounds[0] or (count - 1) * _CHUNK >= rice_bounds[1]:
                    raise ValueError("Invalid multipart Rice chunk count")
            block = weight_link and isinstance(frame, dict) and frame.get("mode") == _block_weight.MODE
            raw = (weight_link and link.uses_owned_raw(size)
                   and isinstance(frame, dict) and frame.get("mode") == "raw")
            if raw and count != (end + size + _CHUNK - 1) // _CHUNK:
                raise ValueError("Invalid multipart full weight chunk count")
            if block:
                encoded = frame.get("encoded_bytes")
                if (type(encoded) is not int or not 0 < encoded < size
                        or count != (end + encoded + _CHUNK - 1) // _CHUNK):
                    raise ValueError("Invalid multipart block weight chunk count")
            started = time.perf_counter()
            decoder = link.stream(phase, frame, size)
            if decoder is not None:
                decode_s = time.perf_counter() - started
                block_batched = block and batch_chunks
                ahead = weight_prefetch if block_batched else None
                width = weight_window_chunks if batch_chunks and (block or raw) else _WEIGHT_WINDOW_CHUNKS
                if type(width) is not int or not 1 <= width <= _MAX_WEIGHT_WINDOW_CHUNKS:
                    raise ValueError("Invalid grouped weight receive window")
                try:
                    if ahead is not None:
                        ahead.start(window_keys(1, min(1 + width, count)))
                    started = time.perf_counter()
                    decoder.feed(memoryview(first)[end:])
                    decode_s += time.perf_counter() - started
                    del first
                    for piece in remaining(ahead, width):
                        started = time.perf_counter()
                        decoder.feed(piece)
                        decode_s += time.perf_counter() - started
                        del piece
                finally:
                    # A pending native read must finish before this connection can send ACKs.
                    if ahead is not None:
                        ahead.drain()
                link.observed_download(body_bytes, seconds + decode_s if raw else seconds, phase)
                started = time.perf_counter()
                weights = decoder.finish()
                decode_s += time.perf_counter() - started
                if weight_link:
                    link.observed_stream_decode(phase, frame, 0. if raw else decode_s)
                    link.observed_weight_read(phase, body_bytes, seconds)
                else:
                    link._decode_s = decode_s
                return header, weights, count

    chunks = [first]
    if rice_bounds is None:
        chunks.extend(remaining())
    else:
        minimum, maximum = rice_bounds
        for chunk in remaining():
            if body_bytes > maximum:
                raise ValueError("Multipart Rice frame exceeds expected size")
            chunks.append(chunk)
        if body_bytes < minimum:
            raise ValueError("Truncated multipart Rice frame")
    read_s = seconds
    started = time.perf_counter()
    data = b"".join(chunks)
    seconds += time.perf_counter() - started
    link.observed_download(body_bytes, seconds, phase)
    header, end = _frame_header(data)
    payload = data[end:]
    if "error" not in header:
        payload = link.receive(phase, header["weight_frame"], payload, size)
        if weight_link:
            link.observed_weight_read(phase, body_bytes, read_s)
    return header, payload, count


def _get_gradient_chunks(store, key, count, gradient_clock=None, *, prefetched=False, last_read=None):
    """Read the pieces of an already published multipart gradient in bounded windows."""
    started = time.perf_counter() if gradient_clock is not None else None
    batch = True
    start = 0
    while start < count:
        stop = min(start + 4, count)
        if stop == count - 1:
            # Avoid a separate Store round trip for the final singleton.
            stop = count
        keys = [f"{key}/{index}" for index in range(start, stop)]
        start = stop
        if batch and len(keys) > 1:
            try:
                values = store.multi_get(keys)
            except NotImplementedError:
                batch = False
            else:
                if len(values) != len(keys):
                    raise ValueError("Incomplete grouped gradient chunk window")
                if stop == count and last_read is not None:
                    last_read.append(time.perf_counter())
                yield from values
                del values
                continue
        for part in keys:
            value = store.get(part)
            if stop == count and last_read is not None and part == keys[-1]:
                last_read.append(time.perf_counter())
            yield value
    if started is not None:
        ended = time.perf_counter()
        gradient_clock.append(ended - started)
        if prefetched:
            gradient_clock.extend((started, ended))


def _get(store, key, download=None, phase=None, *, weight_size=None, batch_weight_chunks=False,
         batch_gradient_chunks=0, gradient_clock=None, strict_gradient_bound=False, manifest=None,
         weight_prefetch=None, weight_window_chunks=_WEIGHT_WINDOW_CHUNKS):
    manifest_requested = time.perf_counter() if strict_gradient_bound and gradient_clock is not None else None
    data = store.get(key) if manifest is None else manifest
    offset = 0
    if data[:1] == b"I":
        # Parse past the tag in the original buffer instead of copying the frame.
        offset, count = 1, 0
    elif data[:1] == b"C" and len(data) == 9:
        count, = struct.unpack("<Q", data[1:])
        if strict_gradient_bound and not 1 <= count <= batch_gradient_chunks:
            raise ValueError("Invalid speculative gradient chunk count")
        if weight_size is not None and (isinstance(download, _rice_weight.RiceWeightLink)
                or isinstance(download, _WeightLink) and download.bounds_weight_stream(weight_size)):
            # Bounded readers require the header inside the first chunk.
            maximum_count = 1 + (weight_size + _CHUNK - 1) // _CHUNK
            if not 2 <= count <= maximum_count:
                raise ValueError("Invalid multipart weight manifest count")
        if weight_size is not None and count >= 2:
            return _get_weight_chunks(store, key, count, download, phase, weight_size, batch_weight_chunks,
                                      weight_prefetch, weight_window_chunks)
        start = time.perf_counter() if download is not None else None
        if 1 < count <= batch_gradient_chunks:
            data = b"".join(_get_gradient_chunks(store, key, count, gradient_clock, prefetched=strict_gradient_bound))
            if manifest_requested is not None:
                gradient_clock.append(manifest_requested)
        else:
            data = b"".join(store.get(f"{key}/{i}") for i in range(count))
        if download is not None:
            # The batched constructor path measures the numeric reads before joining the body.
            elapsed = (gradient_clock[0] if phase == "init" and gradient_clock
                       else time.perf_counter() - start)
            download.observed_download(len(data), elapsed, phase)
    else:
        raise ValueError("Invalid hybrid Store message")
    header, end = _frame_header(data, offset)
    payload = data[end:]
    if weight_size is not None and "error" not in header:
        payload = download.receive(phase, header["weight_frame"], payload, weight_size)
    return header, payload, count


def _delete(store, key, count):
    for i in range(count):
        store.delete_key(f"{key}/{i}")
    store.delete_key(key)


def _discard_frame(store, key, count=None):
    """Remove a stopped writer's ordinary frame even if its manifest could not be decoded."""
    if count is not None:
        _delete(store, key, count)
        return
    index = 0
    while store.delete_key(f"{key}/{index}"):
        index += 1
    store.delete_key(key)


def _is_apple_m5(torch):
    try:
        return torch.backends.mps.get_name() == "Apple M5"
    except (AttributeError, RuntimeError, OSError):
        return False


def _m5_split_copy(torch):
    split_copy = getattr(torch, "split_with_sizes_copy", None)
    return split_copy if callable(split_copy) and _is_apple_m5(torch) else None


def _cuda_split_copy(torch):
    """Use the native CUDA out kernel only when this PyTorch build provides it."""
    split = getattr(torch, "split_with_sizes_copy", None)
    try:
        if (not callable(split) or torch.version.cuda is None
                or not torch._C._dispatch_has_kernel_for_dispatch_key("aten::split_with_sizes_copy.out", "CUDA")):
            return None
    except (AttributeError, RuntimeError, OSError, TypeError):
        return None

    def copy_splits(flat, sizes):
        # Each parameter owns its gradient, even when a caller retains it across updates.
        parts = [flat.new_empty(size) for size in sizes]
        split(flat, sizes, out=parts)
        return parts

    return copy_splits


def _first_batch_pilot_caps(kinds):
    accelerators = ("mps", "cuda")
    if len(kinds) == 4 and kinds[0] in accelerators and kinds[1] == kinds[3] == "cpu":
        if kinds[2] == "cpu":
            return _first_batch_pilot.CAPS
        if kinds[2] in accelerators:
            return _first_batch_pilot.DUAL_CAPS
    return None


def _matches_first_batch_ranges(actual, expected):
    return type(actual) is list and all(type(bound) is int for bound in actual) and actual == expected


class HybridTrainer:
    """Assign disjoint global-batch slices to one device per process.

    Give all ranks the same Store, a fresh prefix and the same model architecture.
    Move each model to its local device before constructing its optimizer. Rank 0
    owns the optimizer and broadcasts parameters and registered buffers after each
    update; other ranks may pass optimizer=None. Gradients are reduced in FP32.
    With approximate_gradients enabled, compatible workers can send a rounded
    BF16 representation across a previously measured slow grouped uplink.
    The loss callback returns the mean of per-sample losses over its assigned
    slice. Batch-coupled objectives and global BatchNorm statistics require their
    own cross-shard implementation. Registered buffers use rank 0's local state.
    To enable first_batch_calibration, opt in on every rank and use a deterministic,
    sample-separable FP32 loss whose gradients are independent of batching, rank
    and execution order. The eligible initial batch is distributed across two
    pairs of workers. Rank 0 must use SGD and the model must have no buffers.
    cuda_bulk_gradients lets a CUDA root in a local CUDA/CPU pair upload dense
    FP32 AdamW gradients together. This requires a temporary device buffer and
    falls back to individual copies when the layout or device is ineligible.
    frozen_base=True verifies identical immutable parameters on every rank
    before synchronizing only trainable parameters and all buffers. Use an
    optimizer over trainable parameters only. Never write through .data or
    untracked external storage. Restart before changing trainability.
    A failed collective is terminal; restart from a checkpoint with a new prefix.
    Configure the shared Store's timeout to bound a disconnected worker's wait.
    """

    def __init__(self, model, optimizer, store, *, rank, world_size, device, prefix, dynamic=True, _cluster_nodes=None,
                 _retire_body_owner=None, _native_libuv=False, approximate_weights=False, approximate_gradients=False,
                 first_batch_calibration=False, cuda_bulk_gradients=False, frozen_base=False, _partition_context=None,
                 _restored_base=None):
        if world_size < 1 or not 0 <= rank < world_size or not prefix:
            raise ValueError("Expected a valid rank, world size and a fresh, nonempty Store prefix")
        self.torch = require_torch()
        self.model, self.optimizer = model, optimizer
        self.store, self.rank, self.world_size = store, rank, world_size
        self.device, self.prefix, self.dynamic = self.torch.device(device), str(prefix), bool(dynamic)
        self._rates = [1.] * world_size
        self._observed = [False] * world_size
        self._totals = [0] * world_size
        self._history = []
        self._failed = False
        self._worker_cpu_budget = None
        self._warm_tail = (WarmTailPlanner()
                           if world_size > 1 and self.device.type == "mps" and _is_apple_m5(self.torch) else None)
        self._changes = 0
        self._flat_put = _put  # The initialization collective uses public framing.
        nodes = _cluster_nodes
        multinode = (type(nodes) is tuple and len(nodes) == world_size and
                     all(type(n) is int and n >= 0 for n in nodes) and len(set(nodes)) > 1)
        layout_id = hashlib.sha256(json.dumps(nodes).encode()).hexdigest() if multinode else None
        warm_root_offer = _warm_allocation.root_group_offer(nodes, layout_id) if self.dynamic else None
        protected_pair = multinode and world_size == 3 and nodes[0] != nodes[1] == nodes[2]
        proposed_owner = _retire_body_owner
        retirement_offer = (f"{proposed_owner}:{layout_id}" if multinode and type(proposed_owner) is int
                            and 0 < proposed_owner < world_size and nodes[proposed_owner] != nodes[0] else None)
        self._state = [*model.parameters(), *model.buffers()]
        self._frozen_base = None
        self._trainable = [p for p in model.parameters() if p.requires_grad]
        self._parameter_ids = tuple(id(p) for p in model.parameters())
        self._schema = self._current_schema()
        self._first_batch_calibration_session = None
        self._first_batch_calibration_caps = None
        self._first_batch_calibration_proof = None
        calibration_offer = (
            layout_id if first_batch_calibration is True and self.dynamic and multinode
            and world_size == 4 and nodes[0] == nodes[1] and nodes[2] == nodes[3]
            and approximate_weights is False and approximate_gradients is False
            and self._trainable and len(self._state) == len(self._parameter_ids)
            and all(p.dtype == self.torch.float32 for p in self._state)
            and (rank != 0 or (type(optimizer) is self.torch.optim.SGD
                               and all(group.get("differentiable") is False for group in optimizer.param_groups)))
            else None
        )

        self._groups = self._local = self._weight_link = self._pair = None
        self._block8_active = False
        self._root_pair_exact_weights = False
        self._wide_uplink = None
        self._dual_wide = None
        self._gradient_grant = None
        self._exact_gradient_codec = None
        self._exact_policy = None
        self._exact_permitted = 0
        self._exact_basis = None
        self._exact_write_staged = self._exact_write_committed = self._exact_previous_wire = None
        self._exact_fast_writer = None
        self._batch_gradient_chunks = 0
        self._gradient_prefetch = None
        self._weight_prefetch = None
        self._retire_body_owner = self._retire_bodies = None
        self._retire_controls = False
        self._uplink_bytes = 0
        self._uplink_sender = self._uplink_dispatcher = self._uplink_clock = self._pending_uplink = None
        self._uplink_cap_agnostic = False
        self._group_latency = None
        self._uplink_wake = False
        self._uplink_tail_rank = None
        uplink_groups, uplink_bytes = None, 0
        if (multinode and world_size >= 3 and self.dynamic and _native_libuv is True
                and (proposed_owner is None or retirement_offer is not None)
                and _native_tcp_connection(store, self.torch.distributed)):
            uplink_bytes = sum(p.numel() * 4 for p in self._trainable)
            if _uplink_dispatch.supported_size(uplink_bytes):
                members = {}
                for i, node in enumerate(nodes):
                    members.setdefault(node, []).append(i)
                if 2 <= len(members) <= 3:
                    uplink_groups = list(members.values())
        latency_offer = _group_latency_balance.offer(
            uplink_groups, layout_id, uplink_bytes,
            exact=approximate_weights is False and approximate_gradients is False)
        compressible_groups = (uplink_groups is not None and len(uplink_groups) == 2
                               and _uplink_dispatch.supported_compression_size(uplink_bytes))
        gradient_backend = None
        if (approximate_gradients is True and compressible_groups
                and all(p.dtype == self.torch.float32 for p in self._trainable)):
            gradient_backend = _gradient_uplink.array_backend()
        exact_backend = None
        if (approximate_gradients is False and compressible_groups
                and all(p.dtype == self.torch.float32 for p in self._trainable)
                and rank in (0, uplink_groups[1][0])):
            exact_backend = _exact_group_gradient.backend()
        root_pair_offer = (layout_id if gradient_backend is not None and approximate_weights is False
                           and uplink_groups == [[0, 1], [2]] else None)
        root_pair_weight_offer = _root_pair_weight_offer(
            uplink_groups, layout_id, [*self._trainable, *model.buffers()] if frozen_base is True else self._state,
            self.torch.float32, uplink_bytes,
            approximate_weights=approximate_weights, approximate_gradients=approximate_gradients,
            requires_encoder=rank == 0)
        wide_codec = wide_offer = None
        wide_host_groups = (uplink_groups == [[0, 1], [2, 3]] and sys.byteorder == "little"
                            and approximate_weights is False and approximate_gradients is False
                            and all(p.dtype == self.torch.float32 for p in self._trainable))
        if ((root_pair_weight_offer is not None or wide_host_groups) and retirement_offer is None
                and _wide_gradient.supports(uplink_bytes)):
            if rank in (0, 2):
                wide_codec = _wide_gradient.native_backend()
            if rank not in (0, 2) or wide_codec is not None:
                wide_offer = [layout_id, uplink_bytes]
        wide_v2_offer = (wide_offer if wide_offer is not None
                         and (rank not in (0, 2) or _wide_gradient.supports_v2(wide_codec)) else None)
        dual_codec = dual_offer = None
        if (uplink_groups is not None and len(uplink_groups) == 3 and retirement_offer is None
                and sys.byteorder == "little" and _wide_gradient.supports(uplink_bytes)
                and approximate_weights is False and approximate_gradients is False
                and all(p.dtype == self.torch.float32 for p in self._trainable)):
            representatives = tuple(group[0] for group in uplink_groups)
            if rank in representatives:
                dual_codec = _wide_gradient.native_backend()
            if rank not in representatives or _wide_gradient.supports_v2(dual_codec):
                dual_offer = [layout_id, uplink_bytes]
        # Init ACKs must work before any rank knows what its peers support.
        self._ack_success = b""
        self._startup_sample = self._startup_init_weights = None
        self._initial_block_sample = None
        same_node_pair = world_size == 2 and (nodes is None or (
            type(nodes) is tuple and len(nodes) == 2 and all(type(node) is int and node >= 0 for node in nodes)
            and nodes[0] == nodes[1]))
        # Flat pairs only. Agree in the existing init exchange before either
        # worker uses the cold-start mailboxes on behalf of a historical hint.
        hint = None
        if _partition_context is not None:
            if not self.dynamic:
                hint = "fixed_schedule"
            elif first_batch_calibration or approximate_weights or approximate_gradients:
                hint = "incompatible_mode"
            elif world_size != 2 or not nodes:
                hint = "requires_pair"
            else:
                hint = _history_partition.offer(_partition_context.selection, _partition_context.ranks)
        hint_key = _history_partition.CAPABILITY
        pair_sizes = None
        host_block_offer = shared_block_offer = None
        shared_init_offer = None

        def describe():
            nonlocal pair_sizes, host_block_offer, shared_block_offer, shared_init_offer
            if self.device.type not in ("cpu", "cuda", "mps"):
                raise ValueError("Hybrid training requires a CPU, MPS or CUDA device")
            if rank == 0 and (optimizer is None or not set(self._parameter_ids).issuperset(
                    id(p) for group in optimizer.param_groups for p in group["params"])):
                raise ValueError("Rank 0 needs an optimizer for this model")
            if not self._trainable or any(not p.is_floating_point() for p in self._trainable):
                raise ValueError("Expected real floating-point trainable parameters")
            if any(self.torch.is_inference(p) for p in self._trainable):
                raise ValueError("Create trainable parameters outside torch.inference_mode()")
            for t in self._state:
                if (t.layout != self.torch.strided or t.device.type != self.device.type
                        or (self.device.index is not None and self.device.type != "cpu" and t.device.index != self.device.index)):
                    raise ValueError("All model parameters and buffers must be dense on the local device")
                if self.device.type == "cuda" and self.device.index is None:
                    # Use the model's card for copies and timing, even if the current card changes.
                    self.device = t.device
            layout = [(kind, name, list(t.shape), str(t.dtype), t.requires_grad)
                      for kind, entries in (("p", model.named_parameters()), ("b", model.named_buffers()))
                      for name, t in entries]
            sig = hashlib.sha256(json.dumps(layout).encode()).hexdigest()
            if type(frozen_base) is not bool:
                raise ValueError("frozen_base must be a boolean")
            if frozen_base:
                from ._frozen_base import FrozenBase
                if _restored_base is None:
                    self._frozen_base = FrozenBase(model, optimizer)
                else:
                    # Only the coordinator loaded a checkpoint. Helpers always
                    # hash their own replicas before joining the collective.
                    if rank != 0 or type(_restored_base) is not FrozenBase:
                        raise ValueError("Invalid frozen base restore context")
                    _restored_base.check_model(model, optimizer)
                    self._frozen_base = _restored_base
                self._state = [*self._trainable, *model.buffers()]
                # Distinct schema also prevents an old coordinator from
                # sending a full state frame to a compact receiver.
                sig = "frozen_v1:" + sig
            state_bytes = sum(t.numel() * t.element_size() for t in self._state) if world_size > 1 else 0
            info = dict(layout=sig, dynamic=self.dynamic, device=str(self.device),
                        host_protocol=int(world_size > 2 and state_bytes >= _MIN_HOST_STATE_BYTES))
            info[_TOKEN_SUMS] = True
            if isinstance(hint, dict):
                info[hint_key] = hint
            if self._frozen_base is not None:
                info["frozen_v1"] = self._frozen_base.fingerprint
            if same_node_pair and _CHUNK <= state_bytes <= _MAX_PAIR_SLOT_BYTES:
                # A frozen floating parameter can be enabled after initialization.
                grad_bytes = self._gradient_capacity()
                if grad_bytes <= _MAX_PAIR_SLOT_BYTES:
                    pair_sizes = state_bytes, grad_bytes
                    info[_PAIR_SLOT] = 1
            if multinode and self.dynamic:
                info["cpu_rate_v1"] = layout_id
                if world_size >= 3:
                    info["slow_rank_probe_v1"] = layout_id
                    info["slow_rank_recovery_v1"] = layout_id
                    info[_cpu_cap_rate.CAPABILITY] = layout_id
                    info[_cpu_cap_rate.CAPABILITY_V2] = layout_id
            if world_size > 1:
                info["ack_protocol"] = 1
                if self.dynamic:
                    info[_ROUTE_FEEDBACK] = True
            if self.dynamic and (world_size in (3, 4) or warm_root_offer is not None):
                info[_warm_allocation.CAPABILITY] = 1
                info[_warm_allocation.MIXED_CAPS] = 1
                info[_warm_allocation.CAP_AGNOSTIC] = True
                info[_warm_allocation.GROUP_PACED] = True
                info[_warm_allocation.UPLINK_FIRST] = True
                info[_warm_allocation.GROUP_BOUNDS] = True
                info[_warm_allocation.COLD_TAIL_COST] = True
                if self._warm_tail is not None:
                    info[_warm_allocation.M5_CAPABILITY] = True
                if warm_root_offer is not None:
                    info[_warm_allocation.ROOT_GROUP] = warm_root_offer
            if info["host_protocol"]:
                info["group_fallback"] = 1
                if calibration_offer is not None:
                    info[_first_batch_pilot.CAPABILITY] = calibration_offer
                shared_init_offer = _host_initial_state.offer(nodes, layout_id, state_bytes, _CHUNK)
                if shared_init_offer is not None:
                    info[_host_initial_state.CAPABILITY] = shared_init_offer
                if protected_pair and _host_signal.available():
                    try:
                        timeout = store.timeout
                    except Exception:
                        timeout = None
                    if isinstance(timeout, timedelta) and timeout >= timedelta(milliseconds=4):
                        info["host_unix_v1"] = layout_id
                if uplink_groups is not None:
                    info[_uplink_dispatch.CAPABILITY] = _uplink_dispatch.VERSION
                    info[_uplink_dispatch.CAP_AGNOSTIC] = layout_id
                    info[_uplink_dispatch.DUPLEX] = layout_id
                    info[_uplink_dispatch.TAIL_M5] = self._warm_tail is not None
                    if latency_offer is not None:
                        info[_group_latency_balance.CAPABILITY] = latency_offer
                        info[_group_latency_balance.CONTEXT_CAPABILITY] = latency_offer
                        info[_group_latency_balance.MIXED_CAPABILITY] = latency_offer
                        info[_group_latency_balance.DUAL_GPU_CAPABILITY] = latency_offer
                if gradient_backend is not None:
                    info[_gradient_uplink.CAPABILITY] = _gradient_uplink.offer(layout_id, uplink_bytes)
                if exact_backend is not None:
                    info[_exact_group_gradient.CAPABILITY] = _gradient_uplink.offer(layout_id, uplink_bytes)
                if root_pair_offer is not None:
                    info[_ROOT_PAIR_GRADIENTS] = root_pair_offer
                if root_pair_weight_offer is not None:
                    info[_ROOT_PAIR_EXACT_WEIGHT] = root_pair_weight_offer
                if wide_offer is not None:
                    info[_wide_uplink.CAPABILITY] = wide_offer
                    if wide_v2_offer is not None:
                        info[_wide_gradient.CAPABILITY_V2] = wide_v2_offer
                    if root_pair_weight_offer is not None:
                        info[_wide_uplink.HANDOFF] = layout_id
                if dual_offer is not None:
                    info[_dual_wide.CAPABILITY] = dual_offer
                    info[_dual_wide.LANE_CAPABILITY] = dual_offer
                if retirement_offer is not None:
                    info["retire_body_v1"] = retirement_offer
                    info["retire_control_v1"] = retirement_offer
            if (info["host_protocol"] and nodes is None) or multinode:
                max_grad = self._gradient_capacity()
                if max(state_bytes, max_grad) >= _CHUNK and _supports_large_inline(store, self.torch.distributed):
                    if info["host_protocol"]:
                        info["coalesced_frame"] = 1
                    if multinode:
                        info["flat_frame_v1"] = layout_id
            if world_size == 2 and self.dynamic:
                info["cold_protocol"] = 2
                info["cold_fill_tail"] = 1
                if sys.platform == "darwin" and self.device.type == "mps":
                    info["m5"] = self._warm_tail is not None
                if rank == 1:
                    _, info["local_probe"] = _offer(probe, 32)
            if info["host_protocol"] and state_bytes >= _MIN_WEIGHT_BYTES:
                info["weight_protocol"] = 3
                if (multinode and world_size == 4 and nodes[0] == nodes[1] != nodes[2] == nodes[3]
                        and approximate_weights is False and _block_weight_policy.supported_size(state_bytes)
                        and _native_libuv is True and _native_tcp_connection(store, self.torch.distributed)
                        and all(t.dtype == self.torch.float32 for t in self._state)
                        and (rank not in (0, 2) or _block_weight.discover() is not None)):
                    host_block_offer = [layout_id, state_bytes, _block_weight.MODE]
                    info[_HOST_BLOCK_WEIGHT] = host_block_offer
                    info[_HOST_INITIAL_BLOCK_WEIGHT] = host_block_offer
                    if rank == 2:
                        self._initial_block_sample = ConstructorSample(state_bytes)
                if (uplink_groups is not None and len(uplink_groups) == 3
                        and approximate_weights is False and _block_weight_policy.supported_size(state_bytes)
                        and all(t.dtype == self.torch.float32 for t in self._state)):
                    representatives = tuple(group[0] for group in uplink_groups)
                    if rank not in representatives or _block_weight.discover() is not None:
                        shared_block_offer = [layout_id, state_bytes, _block_weight.MODE]
                        info[_HOST_SHARED_BLOCK_WEIGHT] = shared_block_offer
                if (approximate_weights is True and multinode
                        and _quantized_weight.supports(self.torch, model, optimizer, rank, state_bytes)):
                    info[_quantized_weight.CAPABILITY] = layout_id
                if multinode and _rice_weight.supports(self.torch, self._state, state_bytes):
                    info[_rice_weight.CAPABILITY] = layout_id
                if (multinode and sys.byteorder == "little" and state_bytes <= _STARTUP_LIMIT
                        and all(t.dtype == self.torch.float32 for t in self._state)
                        and (rank != 0 or self._can_use_startup_codec())):
                    self._startup_sample = ConstructorSample()
                    info[_STARTUP_CODEC] = layout_id
            return info, b""

        def initialize(messages):
            if len({h.get("frozen_v1") for h, _ in messages}) != 1:
                raise ValueError("Frozen base mismatch between workers")
            schemas = {(h["layout"], h["dynamic"]) for h, _ in messages}
            if len(schemas) != 1:
                raise ValueError("Worker model layouts or dispatch modes differ")
            compatible = world_size > 2 and all(h.get("host_protocol") == 1 for h, _ in messages)
            devices = [h["device"] for h, _ in messages]
            kinds = [self.torch.device(d).type for d in devices]
            pair = world_size == 2 and self.dynamic and set(kinds) in ({"cpu", "cuda"}, {"cpu", "mps"})
            align = pair and "mps" in kinds and any(h.get("m5") for h, _ in messages)
            cold = pair and all(h.get("cold_protocol") == 2 for h, _ in messages)
            local = False
            if align or cold:
                peer = _attach(messages[1][0].get("local_probe"))
                if peer is not None:
                    peer.close()
                    local = True
            weight_peers = [i for i, (header, _) in enumerate(messages) if header.get("weight_protocol") == 3]
            ack_protocol = int(world_size > 1 and all(
                type(h.get("ack_protocol")) is int and h["ack_protocol"] == 1 for h, _ in messages))
            calibration_session = (
                _first_batch_pilot.new_session()
                if (compatible and ack_protocol == 1 and calibration_offer is not None
                    and _first_batch_pilot_caps(kinds) is not None
                    and all(h.get(_first_batch_pilot.CAPABILITY) == calibration_offer for h, _ in messages))
                else None
            )
            coalesced = compatible and all(type(h.get("coalesced_frame")) is int and h["coalesced_frame"] == 1
                                          for h, _ in messages)
            pair_slot = same_node_pair and all(type(h.get(_PAIR_SLOT)) is int and h[_PAIR_SLOT] == 1
                                               for h, _ in messages)
            flat = layout_id is not None and all(h.get("flat_frame_v1") == layout_id for h, _ in messages)
            thread_rates = multinode and self.dynamic and all(h.get("cpu_rate_v1") == layout_id for h, _ in messages)
            slow_probe = thread_rates and world_size >= 3 and all(
                h.get("slow_rank_probe_v1") == layout_id for h, _ in messages)
            recover = slow_probe and all(h.get("slow_rank_recovery_v1") == layout_id for h, _ in messages)
            cap_feedback = (slow_probe and ack_protocol == 1 and "cpu" in kinds
                            and all(h.get(_cpu_cap_rate.CAPABILITY) == layout_id for h, _ in messages))
            cap_recovery = cap_feedback and all(h.get(_cpu_cap_rate.CAPABILITY_V2) == layout_id for h, _ in messages)
            retire = compatible and retirement_offer is not None and all(
                h.get("retire_body_v1") == retirement_offer for h, _ in messages)
            startup_codec = compatible and layout_id is not None and all(
                h.get(_STARTUP_CODEC) == layout_id for h, _ in messages)
            block8_codec = compatible and layout_id is not None and all(
                h.get(_quantized_weight.CAPABILITY) == layout_id for h, _ in messages)
            rice_codec = compatible and ack_protocol == 1 and _rice_weight.negotiate(
                [h for h, _ in messages], layout_id)
            uplink = compatible and slow_probe and uplink_groups is not None and _uplink_dispatch.negotiate(
                [h for h, _ in messages], uplink_groups, uplink_bytes, verified_native=True)
            uplink_cap_agnostic = uplink and all(h.get(_uplink_dispatch.CAP_AGNOSTIC) == layout_id
                                               for h, _ in messages)
            gradient_bf16 = (uplink and ack_protocol == 1 and gradient_backend is not None and all(
                _gradient_uplink.matches(h.get(_gradient_uplink.CAPABILITY), layout_id, uplink_bytes)
                for h, _ in messages))
            gradient_exact = (uplink and ack_protocol == 1 and not gradient_bf16 and exact_backend is not None
                              and all(_gradient_uplink.matches(messages[i][0].get(_exact_group_gradient.CAPABILITY),
                                                               layout_id, uplink_bytes)
                                      for i in (0, uplink_groups[1][0])))
            root_pair = (gradient_bf16 and root_pair_offer is not None and kinds == ["mps", "cpu", "cpu"]
                         and all(h.get(_ROOT_PAIR_GRADIENTS) == root_pair_offer for h, _ in messages))
            root_pair_weights = _root_pair_weight_agreement(
                messages, kinds, root_pair_weight_offer, uplink=uplink, ack_protocol=ack_protocol)
            host_block = (compatible and ack_protocol == 1 and host_block_offer is not None
                          and len(weight_peers) == world_size
                          and all(h.get(_HOST_BLOCK_WEIGHT) == host_block_offer for h, _ in messages))
            host_initial_block = host_block and all(
                h.get(_HOST_INITIAL_BLOCK_WEIGHT) == host_block_offer for h, _ in messages)
            shared_block = (uplink and ack_protocol == 1 and shared_block_offer is not None
                            and len(weight_peers) == world_size
                            and all(h.get(_HOST_SHARED_BLOCK_WEIGHT) == shared_block_offer for h, _ in messages))
            shared_init = compatible and ack_protocol == 1 and shared_init_offer is not None and all(
                h.get(_host_initial_state.CAPABILITY) == shared_init_offer for h, _ in messages)
            duplex = (uplink and not gradient_bf16 and _uplink_dispatch.supported_compression_size(uplink_bytes)
                      and all(h.get(_uplink_dispatch.DUPLEX) == layout_id for h, _ in messages))
            tail_rank = None
            if duplex and len(uplink_groups) == 3 and all(
                    type(h.get(_uplink_dispatch.TAIL_M5)) is bool for h, _ in messages):
                possible = [i for i, (h, _) in enumerate(messages) if h[_uplink_dispatch.TAIL_M5]]
                if len(possible) == 1 and kinds[possible[0]] == "mps":
                    mps = possible[0]
                    for members in uplink_groups[1:]:
                        if len(members) == 2 and mps in members and kinds[next(i for i in members if i != mps)] == "cpu":
                            tail_rank = mps
            heads = [h for h, _ in messages]
            warm_root_group = compatible and ack_protocol == 1 and _warm_allocation.negotiate_root_group(
                heads, warm_root_offer)
            warm_rank = _warm_allocation.negotiate(heads) if self.dynamic else None
            if warm_root_group:
                warm_rank = 0
            warm_uplink_first = warm_rank is not None and uplink and all(
                h.get(_warm_allocation.UPLINK_FIRST) is True for h, _ in messages)
            bounded_warm = warm_uplink_first and all(h.get(_warm_allocation.GROUP_BOUNDS) is True for h, _ in messages)
            latency = None
            if host_block and uplink_cap_agnostic and warm_rank == 0:
                headers = [h for h, _ in messages]
                if kinds == ["mps", "cpu", "cpu", "cpu"]:
                    latency = _group_latency_balance.negotiate(headers, latency_offer)
                elif kinds == ["mps", "cpu", "cuda", "cpu"] and uplink_groups == [[0, 1], [2, 3]]:
                    latency = _group_latency_balance.negotiate_dual_gpu(headers, latency_offer)
            wide = (uplink and ack_protocol == 1 and (root_pair_weights or wide_host_groups and latency is None)
                    and wide_offer is not None and all(
                        h.get(_wide_uplink.CAPABILITY) == wide_offer for h, _ in messages))
            wide_v2 = wide and wide_v2_offer is not None and all(
                h.get(_wide_gradient.CAPABILITY_V2) == wide_v2_offer for h, _ in messages)
            wide_handoff = wide and all(h.get(_wide_uplink.HANDOFF) == layout_id for h, _ in messages)
            dual_few2 = (uplink and ack_protocol == 1 and dual_offer is not None
                         and all(h.get(_dual_wide.CAPABILITY) == dual_offer for h, _ in messages))
            dual_lanes = dual_few2 and all(h.get(_dual_wide.LANE_CAPABILITY) == dual_offer for h, _ in messages)
            protected = (compatible and protected_pair
                         and all(h.get("host_unix_v1") == layout_id for h, _ in messages))
            return dict(devices=devices, host_protocol=compatible, ack_protocol=ack_protocol, align_pair=align and local,
                        **({hint_key: True} if isinstance(hint, dict)
                           and all(h.get(hint_key) == hint for h, _ in messages) else {}),
                        **({_TOKEN_SUMS: True} if all(h.get(_TOKEN_SUMS) is True for h, _ in messages) else {}),
                        **({_first_batch_pilot.CAPABILITY: calibration_session} if calibration_session else {}),
                        **({_ROUTE_FEEDBACK: True} if any(kind in ("mps", "cuda") for kind in kinds)
                           and all(h.get(_ROUTE_FEEDBACK) is True for h, _ in messages) else {}),
                        **({"host_unix_v1": layout_id} if protected else {}),
                        **({_PAIR_SLOT: 1} if pair_slot else {}),
                        **({"cpu_rate_v1": layout_id} if thread_rates else {}),
                        **({"slow_rank_probe_v1": layout_id} if slow_probe else {}),
                        **({"slow_rank_recovery_v1": layout_id} if recover else {}),
                        **({_cpu_cap_rate.CAPABILITY: layout_id} if cap_feedback else {}),
                        **({_cpu_cap_rate.CAPABILITY_V2: layout_id} if cap_recovery else {}),
                        **({"flat_frame_v1": layout_id} if flat else {}),
                        **({"coalesced_frame": 1} if coalesced else {}),
                        **({"retire_body_v1": retirement_offer} if retire else {}),
                        **({"retire_control_v1": retirement_offer} if retire and all(
                            h.get("retire_control_v1") == retirement_offer for h, _ in messages) else {}),
                        **({_STARTUP_CODEC: layout_id} if startup_codec else {}),
                        **({_quantized_weight.CAPABILITY: layout_id} if block8_codec else {}),
                        **({_rice_weight.CAPABILITY: layout_id} if rice_codec else {}),
                        **({_uplink_dispatch.CAPABILITY: _uplink_dispatch.VERSION} if uplink else {}),
                        **({_uplink_dispatch.CAP_AGNOSTIC: layout_id} if uplink_cap_agnostic else {}),
                        **({latency: latency_offer} if latency is not None else {}),
                        **({_gradient_uplink.CAPABILITY: _gradient_uplink.offer(layout_id, uplink_bytes)}
                           if gradient_bf16 else {}),
                        **({_exact_group_gradient.CAPABILITY: _gradient_uplink.offer(layout_id, uplink_bytes)}
                           if gradient_exact else {}),
                        **({_ROOT_PAIR_GRADIENTS: root_pair_offer} if root_pair else {}),
                        **({_ROOT_PAIR_EXACT_WEIGHT: root_pair_weight_offer} if root_pair_weights else {}),
                        **({_HOST_BLOCK_WEIGHT: host_block_offer} if host_block else {}),
                        **({_HOST_INITIAL_BLOCK_WEIGHT: host_block_offer} if host_initial_block else {}),
                        **({_HOST_SHARED_BLOCK_WEIGHT: shared_block_offer} if shared_block else {}),
                        **({_host_initial_state.CAPABILITY: shared_init_offer} if shared_init else {}),
                        **({_wide_uplink.CAPABILITY: wide_offer} if wide else {}),
                        **({_wide_gradient.CAPABILITY_V2: wide_v2_offer} if wide_v2 else {}),
                        **({_wide_uplink.HANDOFF: layout_id} if wide_handoff else {}),
                        **({_dual_wide.CAPABILITY: dual_offer} if dual_few2 else {}),
                        **({_dual_wide.LANE_CAPABILITY: dual_offer} if dual_lanes else {}),
                        **({_uplink_dispatch.DUPLEX: layout_id} if duplex else {}),
                        **({_uplink_dispatch.TAIL_M5: tail_rank} if tail_rank is not None else {}),
                        **({_warm_allocation.CAPABILITY: warm_rank} if warm_rank is not None else {}),
                        **({_warm_allocation.ROOT_GROUP: layout_id} if warm_root_group else {}),
                        **({_warm_allocation.MIXED_CAPS: 1}
                           if warm_rank is not None and _warm_allocation.mixed_caps([h for h, _ in messages]) else {}),
                        **({_warm_allocation.CAP_AGNOSTIC: True} if warm_rank is not None and all(
                            h.get(_warm_allocation.CAP_AGNOSTIC) is True for h, _ in messages) else {}),
                        **({_warm_allocation.GROUP_PACED: True} if warm_rank == 0 and _warm_allocation.group_paced(
                            [h for h, _ in messages]) else {}),
                        **({_warm_allocation.UPLINK_FIRST: True} if warm_uplink_first else {}),
                        **({_warm_allocation.GROUP_BOUNDS: True} if bounded_warm else {}),
                        **({_warm_allocation.COLD_TAIL_COST: True} if bounded_warm and all(
                            h.get(_warm_allocation.COLD_TAIL_COST) is True for h, _ in messages) else {}),
                        cold_fill_tail=cold and align and local and all(h.get("cold_fill_tail") == 1 for h, _ in messages),
                        group_fallback=compatible and all(h.get("group_fallback") == 1 for h, _ in messages),
                        cold_cpu=kinds.index("cpu") if cold and local else None, weight_peers=weight_peers), (
                self._weights() if world_size > 1 else b"")

        with ExitStack() as probe:
            meta = self._exchange("init", describe, initialize)
        self._token_sums = meta.get(_TOKEN_SUMS) is True
        if isinstance(hint, dict) and meta.get(hint_key) is not True:
            hint = "worker_disagreement"
        self._partition_hint = hint
        self._route_feedback = meta.get(_ROUTE_FEEDBACK) is True
        init_weights, init_sample = self._startup_init_weights, self._startup_sample
        self._startup_init_weights = self._startup_sample = None
        initial_block_sample, self._initial_block_sample = self._initial_block_sample, None
        if type(meta.get("ack_protocol")) is int and meta["ack_protocol"] == 1:
            self._ack_success = b"\xff"  # A one-byte success token outside valid UTF-8 error text.
        # Each remote rank uploads one gradient, and all ranks read rank zero's single shared result.
        # A follower on the root's own node keeps its existing gradient framing.
        self._flat_frame_v1 = layout_id if layout_id is not None and meta.get("flat_frame_v1") == layout_id else None
        self._flat_coalesced = self._flat_frame_v1 is not None and (rank == 0 or nodes[rank] != nodes[0])
        self._flat_put = _put_coalesced if self._flat_coalesced else _put
        self._coalesced_frame = type(meta.get("coalesced_frame")) is int and meta["coalesced_frame"] == 1
        self.devices = meta["devices"]
        self._warm_allocation_rank = meta.get(_warm_allocation.CAPABILITY)
        self._warm_allocation_root_group = ()
        self._warm_allocation_mixed_caps = meta.get(_warm_allocation.MIXED_CAPS) == 1
        self._warm_allocation_cap_agnostic = meta.get(_warm_allocation.CAP_AGNOSTIC) is True
        self._warm_allocation_group_paced = meta.get(_warm_allocation.GROUP_PACED) is True
        self._warm_allocation_uplink_first = meta.get(_warm_allocation.UPLINK_FIRST) is True
        self._warm_allocation_group_bounds = meta.get(_warm_allocation.GROUP_BOUNDS) is True
        self._warm_cold_cost = (_warm_allocation.ColdTailCost()
                                if meta.get(_warm_allocation.COLD_TAIL_COST) is True else None)
        self._warm_allocation_history = WarmTailPlanner() if self._warm_allocation_rank is not None else None
        self._pending_warm_allocation = None
        self._watch_cpu_threads = self.device.type == "cpu" and multinode and meta.get("cpu_rate_v1") == layout_id
        self._last_cpu_threads = None
        self._slow_probe_enabled = bool(multinode and self.dynamic and world_size >= 3
                                        and meta.get("slow_rank_probe_v1") == layout_id)
        if self._slow_probe_enabled:
            from . import _slow_rank_probe
            self._slow_probe_algorithm = _slow_rank_probe
            self._slow_probe_layout = tuple(enumerate(nodes))
            self._slow_rank_recovery = meta.get("slow_rank_recovery_v1") == layout_id
            self._slow_probe_state = _slow_rank_probe.State()
        self._cpu_cap_feedback = (_cpu_cap_rate.Feedback(
            (i for i, device in enumerate(self.devices) if self.torch.device(device).type == "cpu"),
            recover_expansion=meta.get(_cpu_cap_rate.CAPABILITY_V2) == layout_id)
            if self._slow_probe_enabled and self._ack_success and meta.get(_cpu_cap_rate.CAPABILITY) == layout_id
            else None)
        self._align_local_pair = meta.get("align_pair", False)
        self._cold_cpu = meta.get("cold_cpu")
        self._cold_fill_tail = meta.get("cold_fill_tail", False)
        self._caps = (None, None)
        host_block_weights = False
        if pair_sizes is not None and type(meta.get(_PAIR_SLOT)) is int and meta[_PAIR_SLOT] == 1:
            _, self._pair = _discover_host_memory(store, self.prefix, rank, world_size, *pair_sizes, pair=True)
        if meta.get("host_protocol"):
            weight_bytes = sum(t.numel() * t.element_size() for t in self._state)
            grad_bytes = self._gradient_capacity()
            root_pair = root_pair_offer is not None and meta.get(_ROOT_PAIR_GRADIENTS) == root_pair_offer
            root_pair_weights = (root_pair_weight_offer is not None
                                 and meta.get(_ROOT_PAIR_EXACT_WEIGHT) == root_pair_weight_offer)
            if _host_initial_state.CAPABILITY not in meta:
                self._prepare_initial_slots(meta, root_pair=root_pair, root_pair_weights=root_pair_weights)
            if self._groups is not None:
                self._root_pair_exact_weights = root_pair_weights and self._groups == uplink_groups
                host_block_weights = (host_block_offer is not None and meta.get(_HOST_BLOCK_WEIGHT) == host_block_offer
                                      and self._groups == [[0, 1], [2, 3]])
                shared_block_weights = (shared_block_offer is not None and self._groups == uplink_groups
                                        and meta.get(_HOST_SHARED_BLOCK_WEIGHT) == shared_block_offer)
                self._members = next(row for row in self._groups if rank in row)
                self._leader = self._members[0]
                if rank == 0 and len(self._groups) > 1 and _native_tcp_connection(store, self.torch.distributed):
                    # Allow bounded metadata beyond the largest possible FP32 gradient.
                    self._batch_gradient_chunks = (grad_bytes + _MAX_INLINE_VALUE + _CHUNK - 1) // _CHUNK
                    if multinode and len(set(nodes)) == 2 and len(self._groups) == 2 and _CHUNK <= grad_bytes <= 16 * _CHUNK:
                        local = [i for i, node in enumerate(nodes) if node == nodes[0]]
                        remote = [i for i, node in enumerate(nodes) if node != nodes[0]]
                        if self._groups == [local, remote]:
                            self._gradient_prefetch = GroupGradientPrefetch(store, remote[0],
                                                                          self._batch_gradient_chunks)
                if (protected_pair and self._groups == [[0], [1, 2]] and self._leader == 1
                        and meta.get("host_unix_v1") == layout_id):
                    try:
                        self._local.signals = _host_signal.connect(
                            store, self.prefix, rank, self._leader, resources=self._local.resources)
                    except BaseException:
                        self._local.close()
                        raise
                if retirement_offer is not None and meta.get("retire_body_v1") == retirement_offer:
                    remote_ranks = tuple(group[0] for group in self._groups[1:])
                    if proposed_owner in remote_ranks:
                        self._retire_body_owner = proposed_owner
                        self._retire_controls = meta.get("retire_control_v1") == retirement_offer
                        self._retire_body_sources = remote_ranks
                        if rank in (0, proposed_owner):
                            # Exception metadata can exceed the normal frame envelope. In that case
                            # continue using immediate cleanup for this generation.
                            max_chunks = (grad_bytes + _MAX_INLINE_VALUE + _CHUNK - 1) // _CHUNK
                            self._retire_bodies = BodyRetirement(store, max_chunks)
                weight_links = len(self._groups) > 1 and all(
                    group[0] in meta.get("weight_peers", ()) for group in self._groups)
                if root_pair and self._groups == uplink_groups:
                    weight_links = False
                self._block8_active = (weight_links and layout_id is not None
                                       and meta.get(_quantized_weight.CAPABILITY) == layout_id)
                if rank == self._leader and weight_links:
                    if self._root_pair_exact_weights:
                        self._weight_link = _WeightLink(
                            stdlib_weight_bytes=weight_bytes if rank else None, block_weight_bytes=weight_bytes,
                            _defer_block_raw_refresh=rank == 0 and _native_libuv is True)
                    elif host_block_weights:
                        self._weight_link = _WeightLink(block_weight_bytes=weight_bytes, block_weight_sender=rank == 0)
                        if init_weights is not None and meta.get(_HOST_INITIAL_BLOCK_WEIGHT) == host_block_offer:
                            if rank == 0:
                                self._weight_link.arm_initial(init_weights)
                            elif initial_block_sample is not None:
                                readers = 1 if _host_initial_state.CAPABILITY in meta else len(self._members)
                                rate = initial_block_sample.grouped_rate(weight_bytes, readers)
                                if rate is not None:
                                    self._weight_link.arm_initial(init_weights, rate_Bps=rate)
                    elif shared_block_weights:
                        self._weight_link = _WeightLink(block_weight_bytes=weight_bytes, block_weight_sender=rank == 0,
                                                        block_weight_readers=len(self._groups) - 1,
                                                        _defer_block_raw_refresh=rank == 0)
                    elif self._block8_active:
                        self._weight_link = _quantized_weight.QuantizedWeightLink()
                        if init_weights is not None and init_sample is not None:
                            self._weight_link.arm(init_weights, init_sample)
                    elif (len(self._groups) == 2 and layout_id is not None
                          and meta.get(_rice_weight.CAPABILITY) == layout_id):
                        self._weight_link = _rice_weight.RiceWeightLink()
                        if init_weights is not None and init_sample is not None:
                            self._weight_link.arm(init_weights, init_sample)
                    elif init_weights is not None and init_sample is not None:
                        self._weight_link = StartupWeightLink()
                        self._weight_link.arm(init_weights, init_sample)
                    else:
                        self._weight_link = _WeightLink()
                self._group_gradient_put = _put_coalesced if self._coalesced_frame else _put
                # WeightLink uses public chunk download observations even for compressed weights.
                self._group_weight_put = self._group_gradient_put if self._weight_link is None else _put
                if (uplink_groups == self._groups
                        and type(meta.get(_uplink_dispatch.CAPABILITY)) is int
                        and meta[_uplink_dispatch.CAPABILITY] == _uplink_dispatch.VERSION):
                    self._uplink_bytes = uplink_bytes
                    if (dual_offer is not None and self._retire_body_owner is None
                            and meta.get(_dual_wide.CAPABILITY) == dual_offer):
                        lanes = (tuple(group[0] for group in self._groups[1:])
                                 if meta.get(_dual_wide.LANE_CAPABILITY) == dual_offer else None)
                        self._dual_wide = _dual_wide.DualWideUplink(rank, uplink_bytes, dual_codec, lanes=lanes)
                    if ((self._root_pair_exact_weights or wide_host_groups) and self._retire_body_owner is None
                            and wide_offer is not None and meta.get(_wide_uplink.CAPABILITY) == wide_offer):
                        wide_version = 2 if (wide_v2_offer is not None and
                                             meta.get(_wide_gradient.CAPABILITY_V2) == wide_v2_offer) else 1
                        self._wide_uplink = _wide_uplink.WideUplink(
                            rank, uplink_bytes, wide_codec, handoff=meta.get(_wide_uplink.HANDOFF) == layout_id,
                            version=wide_version)
                    if exact_backend is not None and _gradient_uplink.matches(
                            meta.get(_exact_group_gradient.CAPABILITY), layout_id, uplink_bytes):
                        self._exact_gradient_codec = exact_backend
                        if self.rank == 0:
                            self._exact_policy = ExactGrant()
                    self._uplink_cap_agnostic = meta.get(_uplink_dispatch.CAP_AGNOSTIC) == layout_id
                    if host_block_weights and self._uplink_cap_agnostic:
                        self._group_latency = _group_latency_balance.make_policy(meta, latency_offer)
                    self._uplink_tail_rank = meta.get(_uplink_dispatch.TAIL_M5)
                    if gradient_backend is not None and _gradient_uplink.matches(
                            meta.get(_gradient_uplink.CAPABILITY), layout_id, uplink_bytes):
                        self._gradient_grant = _gradient_uplink.Grant()
                        self._gradient_backend = gradient_backend
                        self._gradient_trainable = tuple(p.requires_grad for p in model.parameters())
                        self._gradient_mask_size = len(self._trainable)
                        self._gradient_receipt = self._gradient_previous = None
                        self._gradient_cost = _gradient_uplink.Cost()
                    if rank == 0:
                        self._uplink_dispatcher = _uplink_dispatch.Dispatch(
                            self._groups, uplink_bytes, verified_native=True,
                            duplex=meta.get(_uplink_dispatch.DUPLEX) == layout_id)
                    elif rank == self._leader:
                        self._uplink_sender = _uplink_dispatch.Sender(uplink_bytes, verified_native=True,
                                                                      dual=len(self._groups) == 3)
        if warm_root_offer is not None and meta.get(_warm_allocation.ROOT_GROUP) == warm_root_offer:
            if self._groups is not None and self._groups[0] == [0, 1]:
                self._warm_allocation_root_group = (0, 1)
            else:
                self._warm_allocation_rank = self._warm_allocation_history = self._warm_cold_cost = None
        session = meta.get(_first_batch_pilot.CAPABILITY)
        if (calibration_offer is not None and self._groups == [[0, 1], [2, 3]]
                and _first_batch_pilot.valid_session(session)):
            self._first_batch_calibration_caps = _first_batch_pilot_caps([self.torch.device(d).type for d in self.devices])
            self._first_batch_calibration_session = session
        self._batch_weight_chunks = (rank != 0 and self._weight_link is not None
                                     and _native_tcp_connection(store, self.torch.distributed))
        self._weight_window_chunks = _WEIGHT_WINDOW_CHUNKS
        if host_block_weights and self._batch_weight_chunks:
            self._weight_window_chunks = _MAX_WEIGHT_WINDOW_CHUNKS
            self._weight_prefetch = GroupWeightPrefetch(store)
        self._observe_root_publication = (rank == 0 and self._retire_body_owner is not None and not host_block_weights
                                          and self._weight_link is not None
                                          and _native_tcp_connection(store, self.torch.distributed))
        self._publication_wake = False
        prefetch = self._gradient_prefetch
        self._receiver_budget = (ReceiverBudget(self._groups, self._uplink_bytes)
                                 if prefetch is not None and self._uplink_dispatcher is not None
                                 and self._retire_body_owner == prefetch.rank and self._gradient_grant is None else None)
        self._split_copy = (_m5_split_copy(self.torch)
                            if rank == 0 and self.device.type == "mps" and (world_size > 2 or self._pair is not None)
                            else None)
        self._local_cuda_pair = (self._pair is not None and self.torch.device(self.devices[0]).type == "cuda"
                                 and self.torch.device(self.devices[1]).type == "cpu")
        self._cuda_bulk_steps = 0 if cuda_bulk_gradients is True and rank == 0 else None
        if self._cuda_bulk_steps is not None and self._local_cuda_pair:
            self._split_copy = _cuda_split_copy(self.torch)
        self._operator_routing = (_create_operator_routing(self._state[0].device, self._parameter_ids,
                                                          dynamic=self.dynamic)
                                  if world_size > 1 else None)

    def _update_optimizer(self):
        # Check after reduction AND the final cast to each parameter's dtype.
        # A finite loss can have an infinite derivative, or a cast can overflow.
        check_finite_gradients(self.torch, self._trainable)
        if self._operator_routing is None:
            self.optimizer.step()
        else:
            with _automatic_training.collective_optimizer(self.optimizer):
                self.optimizer.step()
        if self.world_size > 1 or self._frozen_base is not None:
            # Hooks may replace buffers or write to the frozen base. Check
            # before synchronizing or accepting even the last local update.
            self._refresh()

    def _can_use_startup_codec(self):
        optimizer = self.optimizer
        return (type(optimizer) is self.torch.optim.AdamW and not optimizer.state
                and all(type(group.get("lr")) in (int, float) and group["lr"] == .0003
                        and type(group.get("weight_decay")) in (int, float) and group["weight_decay"] == .01
                        for group in optimizer.param_groups))

    def close(self):
        """Release mappings and already acknowledged frames after the last collective step."""
        self._failed = True
        error = None
        for cleanup in (self._gradient_prefetch.close if self._gradient_prefetch is not None else None,
                        self._dual_wide.close if self._dual_wide is not None else None,
                        self._weight_prefetch.close if self._weight_prefetch is not None else None,
                        self._weight_link.close if self._weight_link is not None else None,
                        self._local.close if self._local is not None else None,
                        self._pair.close if self._pair is not None else None,
                        self._retire_bodies.retire if self.rank == 0 and self._retire_bodies is not None else None):
            if cleanup is not None:
                try:
                    cleanup()
                except BaseException as exc:
                    if error is None:
                        error = exc
        if error is not None:
            raise error

    def _current_schema(self):
        return [(name, t.shape, t.dtype, t.device, t.layout) for entries in
                (self.model.named_parameters(), self.model.named_buffers()) for name, t in entries]

    def _gradient_capacity(self):
        params = self._trainable if self._frozen_base is not None else self.model.parameters()
        return sum(p.numel() * 4 for p in params if p.is_floating_point())

    def _refresh(self):
        params = list(self.model.parameters())
        if tuple(map(id, params)) != self._parameter_ids or self._current_schema() != self._schema:
            raise ValueError("Model parameters were rebound or the tensor layout changed; start a new hybrid session")
        self._trainable = [p for p in params if p.requires_grad]
        if any(not p.is_floating_point() for p in self._trainable):
            raise ValueError("Expected real floating-point trainable parameters")
        buffers = list(self.model.buffers())  # Modules may replace a buffer during forward.
        if self._frozen_base is not None:
            self._frozen_base.check(self.model, params, buffers)
            self._state = [*self._trainable, *buffers]
        else:
            self._state = [*params, *buffers]
        return [p.requires_grad for p in params]

    def _weights(self):
        torch = self.torch
        pieces = []
        for tensor in self._state:
            flat = tensor.detach().resolve_conj().resolve_neg().reshape(-1).contiguous()
            # Empty and singleton tensors can be contiguous with a non-unit stride.
            if flat.stride(0) != 1:
                flat = flat.clone(memory_format=torch.contiguous_format)
            pieces.append(flat.view(torch.uint8))
        return self._pack_tensor_bytes(pieces)

    def _pack_tensor_bytes(self, pieces, *, direct_single=True):
        torch = self.torch
        if direct_single and len(pieces) == 1 and type(pieces[0]) is torch.Tensor and self._plain_tensor_ops():
            return _tensor_bytes(pieces[0])
        return _tensor_bytes(torch.cat(pieces))

    def _can_apply_weight_buffer(self):
        return self.device.type == "cpu" and self._plain_weight_copy()

    def _plain_tensor_ops(self):
        native = getattr(self.torch, "_C", None)
        function_mode = getattr(native, "_is_torch_function_mode_enabled", None)
        dispatch_depth = getattr(native, "_len_torch_dispatch_stack", None)
        pre_dispatch = getattr(getattr(self.torch, "_ops", None), "_len_torch_dispatch_stack_pre_dispatch", None)
        return (function_mode is not None and dispatch_depth is not None and pre_dispatch is not None
                and not function_mode() and not dispatch_depth() and not pre_dispatch())

    def _plain_weight_copy(self):
        # User dispatch code must not receive an alias of a retained weight basis.
        torch = self.torch
        native = getattr(getattr(torch._C, "TensorBase", None), "copy_", None)
        return (native is not None and torch.Tensor.copy_ is torch.nn.Parameter.copy_ is native
                and self._plain_tensor_ops() and all(
                    type(t) in (torch.Tensor, torch.nn.Parameter) and "copy_" not in vars(t) for t in self._state))

    def _can_reduce_gradient_buffer(self):
        torch = self.torch
        native = getattr(getattr(torch._C, "TensorBase", None), "add_", None)
        return (native is not None and torch.Tensor.add_ is native and self._plain_tensor_ops()
                and all(type(p) is torch.nn.Parameter for p in self._trainable))

    def _load(self, data):
        torch = self.torch
        if len(data) != sum(t.numel() * t.element_size() for t in self._state):
            raise ValueError("Unexpected hybrid model byte count")
        if not data:
            return
        owned_mps = (type(data) is _block_weight._OwnedWeights and self.device.type == "mps"
                     and self._plain_weight_copy())
        cpu_source = type(data) in (_block_weight._OwnedWeights, memoryview) or (type(data) is bytes and len(data) >= _CHUNK)
        direct = owned_mps or (cpu_source and self._can_apply_weight_buffer())
        storage = data if direct else bytearray(data)
        if type(storage) is bytes or (type(storage) is memoryview and storage.readonly):
            # Store frames and read-only peer slots serve only as CPU copy sources.
            buf = _from_readonly_buffer(torch, storage, torch.uint8)
        elif owned_mps:
            # Transfer synchronously into device-owned staging, leaving the retained CPU basis private.
            buf = torch.frombuffer(storage, dtype=torch.uint8).to(self.device, copy=True, non_blocking=False)
        else:
            buf = torch.frombuffer(storage, dtype=torch.uint8).to(self.device)
        offset = 0
        with torch.no_grad():
            for t in self._state:
                size = t.numel() * t.element_size()
                if size:
                    part = buf[offset:offset + size]
                    if offset % t.element_size():
                        part = part.clone()
                    t.copy_(part.view(t.dtype).view(t.shape))
                offset += size

    def _check_acks(self, statuses):
        for status in statuses:
            if status != self._ack_success:
                raise RuntimeError(status.decode(errors="replace") or "Unexpected empty hybrid acknowledgement")

    def _publish_frame(self, put, key, header, data, *, content):
        error = None

        def report_failed_body(exc):
            # The unpublished body has been retired. Readers still need a terminal frame.
            nonlocal error
            error = f"rank {self.rank} could not publish {content}: {type(exc).__name__}: {exc}"
            try:
                return _put(self.store, key, {"error": error}, b"")
            except Exception:
                raise exc from None

        chunks = put(self.store, key, header, data, on_unpublished=report_failed_body)
        return chunks, error

    def _prepare_initial_slots(self, meta, *, root_pair=False, root_pair_weights=False):
        weight_bytes = sum(t.numel() * t.element_size() for t in self._state)
        grad_bytes = self._gradient_capacity()
        self._groups, self._local = _discover_host_memory(
            self.store, self.prefix, self.rank, self.world_size, weight_bytes, grad_bytes,
            group_fallback=meta.get("group_fallback", False),
            **({"allow_root_pair": True} if root_pair else {}),
            **({"verified_root_pair": True} if root_pair_weights else {}))

    def _read_initial_state(self, key):
        sample = self._initial_block_sample
        if sample is not None:
            limit = 1 + (sample.limit + _CHUNK - 1) // _CHUNK
            meta, data, _ = _get(self.store, key, sample, "init", batch_gradient_chunks=limit, gradient_clock=[])
        elif self._startup_sample is not None:
            meta, data, _ = _get(self.store, key, self._startup_sample, "init")
        else:
            meta, data, _ = _get(self.store, key)
        return meta, data

    def _exchange(self, phase, local, combine):
        """Each rank posts exactly once, including errors. Only retire a reply after every reader has applied it."""
        if self._groups is not None:
            return self._exchange_grouped(phase, local)
        base = f"{self.prefix}/{phase}"
        result_key = base + "/result"
        initial = phase == "init"
        state_key = base + "/state" if initial else None
        state_chunks = None
        keys = [f"{base}/ack{i}" for i in range(1, self.world_size)]
        step = phase.isdecimal()
        put = self._flat_put if step else _put
        pair = self._pair if step else None
        try:
            try:
                mine = local()
            except Exception as exc:
                mine = (dict(error=f"rank {self.rank}: {type(exc).__name__}: {exc}"), b"")
            if self.rank:
                if pair is not None:
                    mine = _pair_frame(pair, *mine)
                input_key = f"{base}/rank{self.rank}"
                self._publish_frame(put, input_key, *mine, content="input")
                status = self._ack_success
                operation = "receive"
                shared_init, data = False, b""
                try:
                    if initial:
                        meta, data = self._read_initial_state(result_key)
                    else:
                        meta, data, _ = _get(self.store, result_key)
                    shared_init = initial and _host_initial_state.CAPABILITY in meta
                    if shared_init:
                        self._prepare_initial_slots(meta)
                        body, data = _host_initial_state.receive(self, base, lambda: self._read_initial_state(state_key))
                        if "error" in body:
                            status = body["error"].encode(errors="backslashreplace")
                    if "error" not in meta and status == self._ack_success:
                        operation = "apply"
                        if pair is not None:
                            borrow = self._can_apply_weight_buffer if self._local_cuda_pair else None
                            data = _pair_payload(pair, meta, data, 0, can_borrow=borrow)
                        self._load(data)
                except Exception as exc:
                    error = f"rank {self.rank} could not {operation} weights: {exc}"
                    meta, status = {"error": error}, error.encode(errors="backslashreplace")
                finally:
                    if (shared_init or pair is not None) and type(data) is memoryview:
                        data.release()
                        data = b""
                self.store.set(keys[self.rank - 1], status)
            else:
                messages = [mine]
                unread = 1
                unread_chunks = None
                reading_input = False
                try:
                    if "error" in mine[0]:
                        raise RuntimeError(mine[0]["error"])
                    while unread < self.world_size:
                        reading_input = True
                        key = f"{base}/rank{unread}"
                        head, buf, unread_chunks = _get(self.store, key)
                        _delete(self.store, key, unread_chunks)
                        messages.append((head, buf))
                        unread += 1
                        unread_chunks = None
                        reading_input = False
                        if "error" in head:
                            raise RuntimeError(head["error"])
                    gradient = None
                    if pair is not None:
                        header, data = messages[1]
                        borrow = self._can_reduce_gradient_buffer if self._local_cuda_pair else None
                        gradient = _pair_payload(pair, header, data, 1, can_borrow=borrow)
                        messages[1] = header, gradient
                    try:
                        meta, data = combine(messages)
                    finally:
                        # The follower waits for our result before writing the next gradient.
                        if type(gradient) is memoryview:
                            gradient.release()
                except Exception as exc:
                    error = (f"rank 0 could not collect input from rank {unread}: {exc}" if reading_input
                             else f"{type(exc).__name__}: {exc}")
                    meta, data = dict(error=error), b""
                if self.world_size > 1:
                    if pair is not None:
                        meta, data = _pair_frame(pair, meta, data)
                    if initial and _host_initial_state.CAPABILITY in meta:
                        try:
                            state_chunks = put(self.store, state_key, {}, data)
                        except Exception as exc:
                            meta, data = dict(error=f"rank 0 could not publish initial weights: {exc}"), b""
                    chunks, publication_error = self._publish_frame(
                        put, result_key, meta, b"" if state_chunks is not None else data, content="weights")
                    if publication_error is not None:
                        meta, data = {"error": publication_error}, b""
                    elif state_chunks is not None:
                        self._prepare_initial_slots(meta)
                        if self._groups is not None and len(self._groups[0]) > 1:
                            self._publish_local(_host_initial_state.local_result_key(base, 0), {}, data)
            if keys:
                if self.world_size == 2:
                    statuses = [status if self.rank else self.store.get(keys[0])]
                else:
                    # All replicas must observe any failed application before returning.
                    statuses = self.store.multi_get(keys)
                    seen = [f"{base}/seen{i}" for i in range(1, self.world_size)]
                    if self.rank:
                        self.store.set(seen[self.rank - 1], b"1")
                    else:
                        self.store.wait(seen)
                        for key in seen:
                            self.store.delete_key(key)
                if not self.rank:
                    # ACKs follow the input writes, so even peers we did not read have stopped publishing.
                    for i in range(unread, self.world_size):
                        with suppress(Exception):
                            _discard_frame(self.store, f"{base}/rank{i}", unread_chunks if i == unread else None)
                    if state_chunks is not None:
                        if self._groups is not None:
                            for group in self._groups:
                                if len(group) > 1:
                                    self.store.delete_key(_host_initial_state.local_result_key(base, group[0]))
                        _delete(self.store, state_key, state_chunks)
                    _delete(self.store, result_key, chunks)
                    for key in keys:
                        self.store.delete_key(key)
                self._check_acks(statuses)
            if "error" in meta:
                raise RuntimeError(meta["error"])
            if initial:
                small_constructor = self._startup_sample is not None and _STARTUP_CODEC in meta
                grouped_constructor = (_HOST_INITIAL_BLOCK_WEIGHT in meta
                                       and (self.rank == 0 or self._initial_block_sample is not None))
                if data and (small_constructor or grouped_constructor):
                    self._startup_init_weights = data
            return meta
        except BaseException:
            self._failed = True
            if pair is not None or initial and self._local is not None:
                with suppress(BaseException):
                    self.close()
            raise

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            self.torch.mps.synchronize()

    def _plan(self, total, index):
        if getattr(self, "_slow_probe_enabled", False):
            pending = self._slow_probe_state.probe
            if pending is not None and pending.phase == index and sum(pending.expected) == total:
                return list(pending.expected)
        counts = _allocate(total, self._rates, index)
        return _align_pair(counts, self._rates, self._caps) if self._align_local_pair else counts

    def _first_counts(self, counts, total, cap, index, *, cold, hint):
        """Use the ordinary step mailboxes so small, large and invalid inputs can rendezvous."""
        base = f"{self.prefix}/{index}"
        offer_key, result_key, ack_key = base + "/rank1", base + "/result", base + "/ack1"
        valid_cap = cap is None or type(cap) is int and cap > 0
        bounded_cap = min(cap, total + 1) if valid_cap and cap is not None else None
        offer = dict(cold_offer=2, total=total, cap=bounded_cap)
        if total < 0:
            offer["error"] = "global_samples must be a nonnegative integer"
        elif not valid_cap:
            offer["error"] = "microbatch_size must be a positive integer or None"
        try:
            if self.rank:
                _put(self.store, offer_key, offer, b"")
                decision, _, chunks = _get(self.store, result_key)
                if "error" in decision:
                    self.store.set(ack_key, self._ack_success)
                    raise RuntimeError(decision["error"])
                # Retire the temporary reply before posting the actual training payload on offer_key.
                _delete(self.store, result_key, chunks)
                return decision["counts"], decision.get("partition_hint")

            peer, _, chunks = _get(self.store, offer_key)
            _delete(self.store, offer_key, chunks)
            error = offer.get("error") or peer.get("error")
            if not error and (peer.get("total") != total or peer.get("cold_offer") != 2):
                error = "Workers disagree on global batch size"
            if error:
                # A small-batch peer is already in the ordinary gradient exchange and uses this same acknowledgement.
                chunks = _put(self.store, result_key, {"error": error}, b"")
                self.store.get(ack_key)
                _delete(self.store, result_key, chunks)
                self.store.delete_key(ack_key)
                raise RuntimeError(error)
            caps = [bounded_cap, peer["cap"]]
            if cold:
                counts = _cold_counts(counts, caps, self._cold_cpu, fill_tail=self._cold_fill_tail)
            decision = {}
            if hint is not None:
                counts, decision["partition_hint"] = _history_partition.decide(hint, counts, caps, self.devices)
            _put(self.store, result_key, dict(counts=counts, **decision), b"")
            return counts, decision.get("partition_hint")
        except Exception:
            self._failed = True
            if self._pair is not None:
                with suppress(BaseException):
                    self.close()
            raise

    def step(self, global_samples, compute_loss, *, microbatch_size=None, sequence_length=None,
             next_sequence_length=None, normalization="samples"):
        """Run one collective update over disjoint, half-open sample intervals.

        The update enables gradients in its own scope. Construct trainable
        parameters outside inference mode, or use a TrainingJob factory.

        Each rank can cap the samples passed to compute_loss(start, stop) per
        call with a positive microbatch_size. Return the mean per-sample loss
        for that interval. Gradients accumulate locally with sample weighting
        before one reduction and optimizer update. None uses the whole local
        allocation. Batch-dependent objectives and running buffers see each
        microbatch separately. Replicas receive rank 0's final buffer values.

        With normalization="tokens", all ranks instead return a pair of
        (loss_sum, valid_count) for each interval. The loss is a scalar sum
        over valid targets, and the count is a nonnegative Python integer
        or scalar integer tensor. The global token count normalizes both loss
        and gradients. Scheduling still uses sample counts. Return (zero, 0)
        for a fully masked interval. An all-masked step records valid_tokens=0
        and loss=None, synchronizes buffers, and skips the optimizer update.
        The first-batch calibration pilot supports only sample means.

        Provide the positive sequence_length for a padded token batch only if
        changing microbatch boundaries preserves the loss, gradients and model
        state up to floating-point roundoff. Keep other input shapes, precision
        and execution mode stable for that length. On a participating Apple M5,
        the trainer can then reuse recent widths for the last two microbatches
        without changing their combined sample count or exceeding the cap.

        If all ranks know the next padded length, also pass next_sequence_length.
        In a compatible M5 and two-CPU session, the dispatcher can reuse known
        M5 widths by slightly adjusting the next allocation. It checks the
        next step's global sample count and length before applying it. In
        grouped sessions that agree to keep an uplink allocation when a local
        cap changes, each rank subdivides the allocated interval with its
        current cap.

        In a compatible dynamic cluster, a known next sequence length also
        allows faster sample-rate updates after a CPU lowers its cap, if all
        ranks share the same current, recent and next length.

        With negotiated first-batch calibration, an initial batch of 8192 rows
        padded to length eight can be split into a 128-row probe per rank and
        its remainder. The full batch still produces one optimizer update.
        """
        if self._failed:
            raise RuntimeError("Hybrid session failed; use a fresh prefix to restart")
        # A caller can keep an outer autocast scope open across updates.
        # Nested scopes (even inside an outer disabled scope) can then reuse
        # casts of parameters from before an optimizer step or replica sync.
        # Drop stale casts on entry, and leave validation and the caller
        # fresh weights on every rank, even on a partially failed update.
        self.torch.clear_autocast_cache()
        try:
            with training_mode(self.torch):
                return self._step(global_samples, compute_loss, microbatch_size, sequence_length,
                                  next_sequence_length, normalization)
        finally:
            self.torch.clear_autocast_cache()

    def _step(self, global_samples, compute_loss, microbatch_size, sequence_length,
              next_sequence_length, normalization):
        torch = self.torch
        cap_feedback = getattr(self, "_cpu_cap_feedback", None)
        index = len(self._history)
        pilot_session = self._first_batch_calibration_session if index == 0 else None
        valid = (type(global_samples) is int and global_samples >= 0
                 and (pilot_session is None or global_samples <= sys.maxsize))
        counts = self._plan(global_samples, index) if valid else [0] * self.world_size
        cold = (self._cold_cpu is not None and valid
                and (global_samples > 64 or self._cold_fill_tail and global_samples > 1))
        hint = getattr(self, "_partition_hint", None) if index == 0 else None
        hint_note = None
        if isinstance(hint, str):
            hint_note = dict(applied=False, reason=hint)
            hint = None
        if cold or hint is not None:
            counts, outcome = self._first_counts(counts, global_samples if valid else -1,
                                                  microbatch_size, index, cold=cold, hint=hint)
            if outcome is not None:
                hint_note = outcome
        pending = self._pending_warm_allocation
        if pending is not None:
            planned = pending.for_step(index, global_samples, sequence_length, microbatch_size)
            if planned is not None:
                counts = planned
        pending_uplink = self._pending_uplink
        if pending_uplink is not None:
            phase, total, planned_caps, planned_counts, *shape = pending_uplink
            if (valid and index == phase and global_samples == total
                    and (self._uplink_cap_agnostic or (type(microbatch_size) is int
                                                      and microbatch_size == planned_caps[self.rank]))):
                counts = list(shape[0][1] if shape and sequence_length != shape[0][0] else planned_counts)

        self._host_counts = counts
        planner = self._warm_tail if sequence_length is not None and microbatch_size is not None else None
        warm_rank = self._warm_allocation_rank
        warm_key = _warm_allocation.CAPABILITY
        latency_policy = getattr(self, "_group_latency", None)
        executed_widths = ()
        routing = self._operator_routing
        route_observation = None
        pilot_outcome = None
        by_token = type(normalization) is str and normalization == "tokens"
        by_sample = type(normalization) is str and normalization == "samples"
        valid_tokens = 0

        def objective(first, last):
            nonlocal valid_tokens
            loss = compute_loss(first, last)
            if by_token:
                loss, count = token_loss(torch, loss)
                valid_tokens += count
            elif not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("compute_loss must return a scalar tensor")
            return loss

        def compute():
            nonlocal executed_widths, pilot_outcome
            if pilot_session is not None:
                # Still enter the common preflight on every rank. An absent
                # length opts the entire group out of the sample-only pilot.
                pilot_outcome = _first_batch_pilot.run_pilot(
                    self, tuple(counts), global_samples, compute_loss, microbatch_size,
                    sequence_length if by_sample else None,
                    next_sequence_length, session=pilot_session, allocate=_allocate,
                    expected_caps=self._first_batch_calibration_caps,
                )
                if pilot_outcome.counts is not None:
                    counts[:] = pilot_outcome.counts
                    self._first_batch_calibration_proof = pilot_outcome.proof
                    executed_widths = pilot_outcome.widths
                    try:
                        return finish_compute(pilot_outcome.loss, pilot_outcome.seconds, pilot_outcome.team_changed,
                                              None, None)
                    except Exception as exc:
                        raise RuntimeError(f"First-batch calibration could not prepare rank {self.rank} gradients") from exc
            if not by_sample and not by_token:
                raise ValueError("normalization must be 'samples' or 'tokens'")
            if by_token and not self._token_sums:
                raise ValueError("Token normalization requires support from all workers")
            if not valid:
                raise ValueError("global_samples must be a nonnegative integer")
            if microbatch_size is not None and (type(microbatch_size) is not int or microbatch_size < 1):
                raise ValueError("microbatch_size must be a positive integer or None")
            if sequence_length is not None and (type(sequence_length) is not int or sequence_length < 1):
                raise ValueError("sequence_length must be a positive integer or None")
            if next_sequence_length is not None and (type(next_sequence_length) is not int or next_sequence_length < 1):
                raise ValueError("next_sequence_length must be a positive integer or None")
            self.model.zero_grad(set_to_none=True)
            n = counts[self.rank]
            value, elapsed = 0., 0.
            team_changed = False
            cpu_width = None
            route_window = None
            partition = None
            if n:
                if self._worker_cpu_budget is not None:
                    self._worker_cpu_budget.before_compute()
                begin = sum(counts[:self.rank])
                end = begin + n
                tail_start = midpoint = None
                if microbatch_size is not None and n > microbatch_size:
                    starts = range(begin, end, microbatch_size)
                    if planner is not None:
                        full, tail = divmod(n, microbatch_size)
                        pair = planner.pair(sequence_length, microbatch_size, tail) if tail else None
                        if pair is None:
                            executed_widths = (microbatch_size, tail) if tail else (microbatch_size,)
                        else:
                            tail_start = end - tail - microbatch_size
                            midpoint = tail_start + pair[0]
                            starts = chain(range(begin, tail_start, microbatch_size), (tail_start, midpoint))
                            executed_widths = ((microbatch_size,) if full > 1 else ()) + pair
                elif planner is not None:
                    executed_widths = (n,)
                threads = torch.get_num_threads() if self._watch_cpu_threads else None
                scope = nullcontext()
                if routing is not None:
                    partition = (sequence_length, n, min(n, microbatch_size or n), executed_widths)
                    recovering = self._slow_probe_enabled and (self._slow_probe_state.probe is not None
                                                            or self._slow_probe_state.recovery is not None)
                    scope = routing.capture(partition, allow_probe=not recovering)
                with scope as route_window:
                    self._sync()
                    start = time.perf_counter()
                    if microbatch_size is None or microbatch_size >= n:
                        loss = objective(begin, end)
                        if loss.requires_grad:
                            loss.backward()
                        mean_loss = loss.detach()
                    else:
                        mean_loss = None
                        screen = None
                        if route_window is not None:
                            full_end = end if tail_start is None else tail_start
                            screen = route_window.microbatch_screen((full_end - begin) // microbatch_size)
                        screen_end = begin + 2 * microbatch_size
                        for first in starts:
                            last = midpoint if first == tail_start else min(first + microbatch_size, end)
                            recording = screen is not None and first < screen_end
                            if recording:
                                screen.begin((first - begin) // microbatch_size)
                            loss = objective(first, last)
                            if by_sample:
                                if loss.dtype in (torch.float16, torch.bfloat16):
                                    loss = loss.float()
                                loss = loss * ((last - first) / n)
                            if loss.requires_grad:
                                loss.backward()
                            elif recording:
                                screen.cancelled = True
                            if recording:
                                screen.finish()
                            contribution = loss.detach()
                            mean_loss = contribution if mean_loss is None else mean_loss + contribution
                            del loss
                    self._sync()
                    elapsed = time.perf_counter() - start
                    if route_window is not None and route_window.microbatch is not None:
                        route_window.microbatch.read()
                value = float(mean_loss)
                if not math.isfinite(value):
                    raise ValueError("Non-finite hybrid training loss")
                if threads is not None and elapsed > 0:
                    if threads == torch.get_num_threads():
                        team_changed = self._last_cpu_threads is not None and threads != self._last_cpu_threads
                        self._last_cpu_threads = threads
                        if cap_feedback is not None and not team_changed and microbatch_size is not None:
                            cpu_width = min(n, microbatch_size)
                    elif latency_policy is not None:
                        team_changed = True
            return finish_compute(value, elapsed, team_changed, partition, route_window, cpu_width)

        def finish_compute(value, elapsed, team_changed, partition, route_window, cpu_width=None):
            nonlocal route_observation
            n = counts[self.rank]
            trainable = self._refresh()
            # requires_grad_(False) does not clear an earlier microbatch's
            # gradient. The optimizer would still consume it, even though it
            # would be excluded from reduction, normalization and validation.
            if len(self._trainable) != len(trainable) and any(
                    not active and p.grad is not None for active, p in zip(trainable, self.model.parameters())):
                raise ValueError("A frozen parameter has a pending gradient. Freeze between training steps.")
            if self._block8_active and not _quantized_weight.parameters_safe_layout(torch, self._state):
                raise ValueError(_quantized_weight.LAYOUT_ERROR)
            mask = [p.grad is not None for p in self._trainable]
            if partition is not None and any(mask):
                route_observation = partition, route_window, elapsed, trainable, mask
            payload = b""
            if self.world_size > 1 and any(mask):
                if any(p.grad.layout != torch.strided for p in self._trainable if p.grad is not None):
                    raise ValueError("Hybrid reduction requires dense gradients")
                pieces = [p.grad.detach().resolve_neg().reshape(-1).float()
                          for p in self._trainable if p.grad is not None]
                payload = self._pack_tensor_bytes(pieces, direct_single=self.device.type == "cpu")
            head = dict(n=n, total=global_samples, loss=value, seconds=elapsed, mask=mask, trainable=trainable)
            if by_token:
                head["valid_tokens"] = valid_tokens
            if self._first_batch_calibration_proof is not None:
                head[_first_batch_pilot.RANGES] = self._first_batch_calibration_proof[self.rank]
            if (self._route_feedback and route_observation is not None and route_window is not None
                    and route_window.challenged()):
                head["route_challenger"] = True
            if self._block8_active and global_samples:
                head[_quantized_weight.STEP_ELIGIBLE] = (
                    all(trainable) and (self.rank != 0
                                       or _quantized_weight.optimizer_eligible(torch, self.optimizer, self._trainable)))
            if self._slow_probe_enabled:
                # A cap beyond sys.maxsize cannot divide a realizable rank slice.
                head["probe_cap"] = microbatch_size if microbatch_size is not None and microbatch_size <= sys.maxsize else None
            if cap_feedback is not None:
                shape = _cpu_cap_rate.offer(sequence_length, next_sequence_length, cpu_width)
                if shape is not None:
                    head[_cpu_cap_rate.SHAPE] = shape
            if self._wide_uplink is not None:
                head[_wide_uplink.SHAPE] = (
                    sequence_length if sequence_length is not None and sequence_length <= sys.maxsize else None)
            if team_changed:
                head["team_changed"] = True
            if self._align_local_pair:
                head["cap"] = microbatch_size
            if warm_rank is not None and (pending is not None or next_sequence_length is not None or executed_widths):
                widths = (_warm_allocation.pack_widths(n, microbatch_size, executed_widths)
                          if executed_widths and n <= sys.maxsize and microbatch_size <= sys.maxsize
                          and sequence_length <= sys.maxsize else None)
                head[warm_key] = _warm_allocation.offer(counts, sequence_length, microbatch_size,
                                                       next_sequence_length, widths)
            if pending_uplink is not None:
                head[_UPLINK_COUNTS] = counts
            tail_rank = self._uplink_tail_rank
            if (tail_rank is not None and self._uplink_wake and type(next_sequence_length) is int
                    and 0 < next_sequence_length <= sys.maxsize):
                observed_cap = None
                if tail_rank == self.rank:
                    known = self._warm_tail.known_widths(next_sequence_length)
                    if microbatch_size in known or sequence_length == next_sequence_length and microbatch_size in executed_widths:
                        observed_cap = microbatch_size
                head[_UPLINK_SHAPE] = [next_sequence_length, observed_cap]
            return head, payload

        used_cuda_bulk = False

        def reduce(messages):
            nonlocal used_cuda_bulk
            losses, times, resets = [], [], []
            for i, (head, data) in enumerate(messages):
                if head["total"] != global_samples or head["n"] != counts[i]:
                    raise ValueError("Workers disagree on global batch size or assigned samples")
                if head["trainable"] != messages[0][0]["trainable"]:
                    raise ValueError("Workers disagree on which parameters require gradients")
                losses.append(head["loss"])
                times.append(head["seconds"])
                if head.get("team_changed"):
                    resets.append(i)
                if self.world_size == 1:
                    continue
                mask = head["mask"]
                if len(mask) != len(self._trainable) or len(data) != 4 * sum(
                        p.numel() for p, used in zip(self._trainable, mask) if used):
                    raise ValueError("Unexpected hybrid gradient layout")
            warm = self._collect_warm_allocation([head.get(warm_key) for head, _ in messages], counts) if (
                warm_rank is not None) else None
            tokens = total_tokens([head for head, _ in messages])
            # Token callbacks return sums, so each rank contributes its full
            # numerator, regardless of its assigned number of samples.
            weights = counts if tokens is None else [1] * self.world_size
            denominator = global_samples if tokens is None else tokens
            mean_loss = _weighted_loss(losses, weights, denominator)
            if self.world_size > 1:
                if self._split_copy is None or not self._install_dense_gradients(messages, weights, denominator):
                    self._install_individual_gradients(messages, weights, denominator)
                elif self.device.type == "cuda":
                    used_cuda_bulk = True
            elif tokens:
                with torch.no_grad():
                    for p in self._trainable:
                        if p.grad is not None:
                            p.grad.div_(tokens)
            if denominator:
                self._update_optimizer()
            result = dict(times_s=times, loss=mean_loss)
            if tokens is not None:
                result["valid_tokens"] = tokens
            if self._route_feedback:
                challengers = [i for i, (head, _) in enumerate(messages) if head.get("route_challenger") is True]
                if challengers:
                    result["route_challengers"] = challengers
            if resets:
                result["changed_cpu_teams"] = resets
            if self._slow_probe_enabled:
                result["probe_caps"] = [h.get("probe_cap") for h, _ in messages]
            if cap_feedback is not None:
                shape = _cpu_cap_rate.common_shape(h.get(_cpu_cap_rate.SHAPE) for h, _ in messages)
                if shape is not None:
                    result[_cpu_cap_rate.SHAPE] = shape
            if self._align_local_pair:
                result["caps"] = [h["cap"] for h, _ in messages]
            if warm is not None:
                result[warm_key] = warm
            return result, self._weights() if self.world_size > 1 else b""

        if pilot_session is None:
            record = self._exchange(str(index), compute, reduce)
        else:
            try:
                record = self._exchange(str(index), compute, reduce)
            finally:
                self._first_batch_calibration_proof = None
                self._first_batch_calibration_session = None
            record["first_batch_calibration"] = pilot_outcome.note
        warm = record.pop(warm_key, None)
        uplink = record.pop(_UPLINK_PLAN, None)
        latency_timing = record.pop(_group_latency_balance.OBSERVATION, None)
        if executed_widths:
            planner.observe(sequence_length, executed_widths)
        cold_cost = self._warm_cold_cost
        if cold_cost is not None:
            probing = self._slow_probe_state.probe is not None or self._slow_probe_state.recovery is not None
            if probing or record.get("route_challengers") or record.get("changed_cpu_teams"):
                cold_cost.reset()
                cold_cost = None
        if warm is not None and warm["observed_widths"]:
            length, widths = warm["observed_length"], warm["observed_widths"]
            if cold_cost is not None and self._groups is not None and warm_rank in self._groups[0]:
                known = self._warm_allocation_history.known_widths(length)
                cold_cost.observe(index, length, widths, record.get("probe_caps"), counts,
                                  record["times_s"], warm_rank, known)
            self._warm_allocation_history.observe(length, widths)
        if global_samples:
            self._cold_cpu = None
        if self._align_local_pair:
            self._caps = record.pop("caps")
        if self._slow_probe_enabled:
            rates_before = tuple(self._rates)
        challengers = record.get("route_challengers", ()) if self._route_feedback else ()
        for i, (count, seconds) in enumerate(zip(counts, record["times_s"])):
            self._totals[i] += count
            if self.dynamic and count and seconds > 0 and (i not in challengers or not self._observed[i]):
                try:
                    speed = count / seconds
                except OverflowError:
                    continue
                if not 0 < speed < math.inf:
                    continue
                previous = self._rates[i]
                if i in record.get("changed_cpu_teams", ()):
                    speed = max(previous / 1.5, min(previous * 1.5, speed))
                elif self._observed[i]:
                    mean = (previous + speed) / 2
                    # Halve both operands only when the intermediate sum overflows.
                    speed = mean if math.isfinite(mean) else previous / 2 + speed / 2
                self._rates[i] = speed
                self._observed[i] = True
        next_counts = self._plan(global_samples, index+1)
        ordinary_dispatch = True
        caps = None
        if self._slow_probe_enabled:
            caps = record.pop("probe_caps", None)
            if not isinstance(caps, list):
                caps = [None] * self.world_size
            previous_probe = self._slow_probe_state.probe
            previous_recovery = self._slow_probe_state.recovery
            decision = self._slow_probe_algorithm.advance(
                self._slow_probe_state, layout=self._slow_probe_layout, phase=index,
                counts=counts, caps=caps, times=record["times_s"],
                changed_teams=(*record.get("changed_cpu_teams", ()), *challengers), rates_before=rates_before,
                rates_after=self._rates, ordinary_next=next_counts, dynamic=self.dynamic,
                multi_node=True, negotiated=True, committed=True, recover=self._slow_rank_recovery)
            self._slow_probe_state = decision.state
            self._rates[:] = decision.rates
            tracked = decision.state.probe or previous_probe
            if decision.action in ("recovery_observed", "restore_recovered"):
                tracked = decision.state.recovery or previous_recovery
            record["slow_rank_probe"] = dict(action=decision.action, rank=tracked.rank if tracked else None,
                                             caps=caps, public_next=next_counts)
            next_counts = list(decision.next_counts)
            ordinary_dispatch = decision.action == "public" and decision.state.probe is None
            if cap_feedback is not None:
                shape = record.pop(_cpu_cap_rate.SHAPE, None)
                adjusted = cap_feedback.commit(
                    shape, counts, record["times_s"], rates_before, self._rates,
                    comparable=(ordinary_dispatch and previous_probe is None and previous_recovery is None
                                and decision.state.recovery is None and pilot_session is None
                                and not challengers and not record.get("changed_cpu_teams")))
                if adjusted:
                    next_counts = self._plan(global_samples, index + 1)
                    record["slow_rank_probe"]["public_next"] = next_counts.copy()
                record[_cpu_cap_rate.STATUS] = dict(applied_ranks=adjusted, lengths=shape[:2] if shape is not None else None)
                if cap_feedback.expanded_ranks:
                    record[_cpu_cap_rate.STATUS]["expanded_ranks"] = cap_feedback.expanded_ranks
        self._pending_uplink = None
        self._pending_warm_allocation = None
        mixed_caps = warm.get("caps") if warm is not None else None
        warm_ready = ordinary_dispatch and warm is not None and warm["next_length"] is not None
        if getattr(self, "_warm_allocation_root_group", ()) and (challengers or record.get("changed_cpu_teams")):
            warm_ready = False
        warm_first = warm_ready and mixed_caps is None and not self._warm_allocation_uplink_first
        if warm_first:
            next_counts = self._schedule_warm_allocation(index + 1, global_samples, next_counts, warm, record)
        if uplink is not None:
            delays, early_group, *tail = uplink
            common_tail = tail[0] if tail else 0.
            shape_plan = None
            warm_paced = False
            cold_allowance = 0.
            before = next_counts
            handoff = record.get("gradient_budget", {}).get("source") in (
                _wide_uplink.HANDOFF_SOURCE, _wide_uplink.OBSERVATION_SOURCE)
            if (ordinary_dispatch and self._pending_warm_allocation is None
                    and self._slow_probe_state.recovery is None and caps is not None and any(delays)):
                next_counts = _uplink_dispatch.apply(global_samples, index + 1, self._rates, self._groups,
                                                       delays, before, caps, common_tail_s=common_tail)
                if next_counts != before:
                    if len(tail) == 2:
                        rank, length, observed_cap = tail[1]
                        rounded = _uplink_dispatch.prioritize_m5_cap(index + 1, self._rates, self._groups, delays,
                                                                   next_counts, caps, rank, observed_cap)
                        if rounded != next_counts:
                            shape_plan = (length, tuple(next_counts))
                            next_counts = rounded
                    if handoff:
                        shape_plan = sequence_length, tuple(before)
                    elif shape_plan is None and warm_ready:
                        shifted, cold_allowance = self._warm_group_uplink(index, before, next_counts, warm, caps, delays)
                        if shifted is not None:
                            shape_plan = (warm["next_length"], tuple(next_counts))
                            next_counts = list(shifted)
                            warm_paced = True
                    self._pending_uplink = index + 1, global_samples, tuple(caps), tuple(next_counts)
                    if shape_plan is not None:
                        self._pending_uplink = (*self._pending_uplink, shape_plan)
            record["uplink_dispatch"] = dict(delays_s=delays, early_group=early_group, ordinary=before,
                                              applied=self._pending_uplink is not None)
            if tail:
                record["uplink_dispatch"]["common_ack_tail_s"] = common_tail
            if shape_plan is not None:
                if handoff:
                    record["uplink_dispatch"]["handoff_length"] = shape_plan[0]
                else:
                    record["uplink_dispatch"]["cap_tail"] = dict(length=shape_plan[0], original=list(shape_plan[1]))
                    if warm_paced:
                        record["uplink_dispatch"]["cap_tail"]["warm_m5_widths"] = True
                        if cold_allowance:
                            record["uplink_dispatch"]["cap_tail"]["cold_tail_allowance_s"] = cold_allowance
        if warm_ready and not warm_first and self._pending_uplink is None:
            next_counts = self._schedule_warm_allocation(index + 1, global_samples, next_counts, warm, record)
        if latency_policy is not None:
            next_counts = self._schedule_group_latency(index, global_samples, counts, next_counts, record,
                                                       latency_timing, caps, warm, challengers,
                                                       ordinary_dispatch and uplink is None)
        record.update(step=index + 1, allocations=counts, next_allocations=next_counts)
        if hint_note is not None:
            record["partition_hint"] = hint_note
        if self._history and counts != self._history[-1]["allocations"]:
            self._changes += 1
        if route_observation is not None:
            routing.commit(*route_observation)
        if not self._history and getattr(self, "_selection_trace", None) == {}:
            self._selection_trace.update(allocations=list(record["allocations"]), times_s=list(record["times_s"]))
            if hint_note is not None:
                self._selection_trace["partition_applied"] = hint_note["applied"]
        self._history.append(record)
        completed = getattr(self, "_selection_steps", None)
        if completed is not None:
            completed[0] += 1
        if used_cuda_bulk:
            self._cuda_bulk_steps += 1
        return _snapshot(record)

    def _schedule_group_latency(self, phase, total, counts, ordinary, record, timing, caps, warm, challengers,
                                ordinary_dispatch):
        policy = self._group_latency
        observation = _group_latency_balance.read_observation(
            phase, counts, record["times_s"], caps, warm, self._uplink_bytes, timing,
            mixed=isinstance(policy, _group_latency_balance.MixedContextualPolicy))
        warm_plan = self._pending_warm_allocation
        if (not ordinary_dispatch or self._pending_uplink is not None
                or self._slow_probe_state.recovery is not None or challengers or record.get("changed_cpu_teams")):
            status = policy.skip(phase, "another_policy_has_precedence")
        elif observation is None:
            status = policy.skip(phase, "missing_compatible_raw_observation")
        else:
            status = policy.commit(observation, acknowledged=True)
        plan = policy.plan(phase + 1, ordinary)
        record["group_latency_balance"] = dict(
            reason=plan.reason, observation=status, source_phases=list(plan.source_phases),
            receipt_phase=plan.receipt_phase, remote_residual_s=plan.remote_residual_s,
            ordinary_arrival_s=plan.ordinary_arrival_s, chosen_arrival_s=plan.chosen_arrival_s,
            pack_to_last_read_s=observation.pack_to_last_read_s if observation is not None else None,
            manifest_wait_s=observation.manifest_wait_s if observation is not None else None,
            warm_tails_preserved=plan.emitted and warm_plan is not None, applied=plan.emitted)
        if plan.emitted:
            if warm_plan is not None:
                # The whole-wave moves preserve the tails already chosen by the warm policy.
                self._pending_warm_allocation = _warm_allocation.Pending(
                    phase + 1, total, warm_plan.sequence_length, warm_plan.cap, plan.counts)
            # Use the same sample ranges on all lanes even if the next local cap changes.
            # The resulting observation invalidates the old estimate after that step.
            self._pending_uplink = phase + 1, total, tuple(caps), plan.counts
            return list(plan.counts)
        return ordinary

    def _schedule_warm_allocation(self, phase, total, counts, warm, record):
        length, cap = warm["next_length"], warm["cap"]
        caps = warm.get("caps")
        known = self._warm_allocation_history.known_widths(length)
        rank = self._warm_allocation_rank
        metadata = dict(ordinary=counts, sequence_length=length, cap=cap)
        if caps is None:
            replacement = _warm_allocation.choose(counts, cap, known, rank)
        else:
            root = getattr(self, "_warm_allocation_root_group", ())
            bounds = _warm_allocation.root_group_bounds(counts, caps, self._rates, root) if root else None
            replacement = _warm_allocation.choose_mixed(counts, caps, known, rank, peer_ranks=root or None, bounds=bounds)
            metadata["caps"] = caps
        if replacement is None:
            return counts
        required_cap = cap if caps is None and not self._warm_allocation_cap_agnostic else None
        self._pending_warm_allocation = _warm_allocation.Pending(phase, total, length, required_cap, replacement)
        record["warm_allocation"] = metadata
        return list(replacement)

    def _warm_group_uplink(self, phase, ordinary, planned, warm, caps, delays):
        rank, group = self._warm_allocation_rank, self._groups[0]
        if rank not in group or len(group) < 2:
            return None, 0.
        mixed = warm.get("caps")
        bounded = self._warm_allocation_group_bounds
        if mixed is not None:
            if tuple(mixed) != tuple(caps) or not (bounded or self._warm_allocation_group_paced):
                return None, 0.
        elif not (self._warm_allocation_uplink_first and all(cap == warm["cap"] for cap in caps)):
            return None, 0.
        known = self._warm_allocation_history.known_widths(warm["next_length"])
        if not known:
            return None, 0.
        if mixed is not None and not bounded:
            return _warm_allocation.choose_mixed(planned, caps, known, rank, peer_ranks=group), 0.
        deadline = max(delay + max(planned[rank] / self._rates[rank] for rank in lanes)
                       for lanes, delay in zip(self._groups, delays, strict=True))
        bounds = _warm_allocation.group_bounds(ordinary, planned, caps, self._rates, group, deadline)
        if bounded:
            shifted = _warm_allocation.choose_mixed(planned, caps, known, rank, peer_ranks=group, bounds=bounds)
            if shifted is not None or self._warm_cold_cost is None:
                return shifted, 0.
            allowance = self._warm_cold_cost.for_shape(phase, warm["next_length"], caps)
            m5_deadline = planned[rank] / self._rates[rank] + allowance
            if m5_deadline > deadline:
                # Only a previously seen M5 width may use the allowance. Peer bounds stay fixed.
                bounds.update(_warm_allocation.group_bounds(
                    ordinary, planned, caps, self._rates, (rank,), m5_deadline))
                shifted = _warm_allocation.choose_mixed(planned, caps, known, rank, peer_ranks=group, bounds=bounds)
                if shifted is not None:
                    return shifted, allowance
            return None, 0.
        # Peers on the previous protocol test only the nearest warm choice.
        shifted = _warm_allocation.choose_mixed(planned, caps, known, rank, peer_ranks=group)
        if shifted is not None and all(lower <= shifted[i] <= upper for i, (lower, upper) in bounds.items()):
            return shifted, 0.
        return None, 0.

    def _collect_warm_allocation(self, offers, counts):
        pending = self._pending_warm_allocation is not None
        if pending or any(offer is not None for offer in offers):
            return _warm_allocation.collect(offers, counts, self._warm_allocation_rank, pending=pending,
                                            allow_mixed=getattr(self, "_warm_allocation_mixed_caps", False))

    def report(self):
        result = dict(dynamic=self.dynamic, microbatch_alignment=self._align_local_pair,
                      devices=list(self.devices), samples_by_rank=list(self._totals),
                      steps=len(self._history), dispatch_changes=self._changes, history=_snapshot(self._history))
        if self._frozen_base is not None:
            result["frozen_base"] = dict(fingerprint=self._frozen_base.fingerprint,
                                         omitted_bytes=self._frozen_base.omitted_bytes,
                                         raw_state_bytes=sum(t.numel() * t.element_size() for t in self._state))
        if self._operator_routing is not None:
            result["operator_routing"] = self._operator_routing.report()
        if self._cuda_bulk_steps is not None:
            result["cuda_bulk_gradient_steps"] = self._cuda_bulk_steps
        return result

    def _gradient_source(self, data, *, borrow_slot=False):
        torch = self.torch
        if not data:
            return torch.empty(0, dtype=torch.float32, device="cpu")
        # Borrow only during synchronous accumulation into an independent CPU tensor.
        if type(data) is bytes and len(data) >= _CHUNK and self._can_reduce_gradient_buffer():
            return _from_readonly_buffer(torch, data, torch.float32)
        if (borrow_slot and type(data) is memoryview and not data.readonly
                and self._can_reduce_gradient_buffer()):
            return torch.frombuffer(data, dtype=torch.float32)
        return torch.frombuffer(bytearray(data), dtype=torch.float32)

    def _install_individual_gradients(self, messages, counts, total):
        torch = self.torch
        grads = [None] * len(self._trainable)
        for count, (head, data) in zip(counts, messages):
            buf = self._gradient_source(data, borrow_slot=True)
            chunk = None
            try:
                offset = 0
                for j, (p, used) in enumerate(zip(self._trainable, head["mask"])):
                    if used:
                        chunk = buf[offset:offset + p.numel()].view(p.shape)
                        offset += p.numel()
                        if grads[j] is None:
                            grads[j] = torch.zeros_like(chunk)
                        grads[j].add_(chunk, alpha=count / total)
            finally:
                del chunk, buf  # Do not retain a shared view in an exception traceback.
        for p, grad in zip(self._trainable, grads):
            p.grad = None if grad is None else grad.to(device=p.device, dtype=p.dtype)

    def _install_dense_gradients(self, messages, counts, total, *, merged=None):
        torch = self.torch
        if type(self.optimizer) is not torch.optim.AdamW:
            return False
        if not total or not all(counts):
            return False
        if merged is None:
            nbytes = len(messages[0][1])
            masks = (head["mask"] for head, _ in messages)
        else:
            # Grouped collection has already reduced and packed the final CPU gradient.
            mask, flat = merged
            nbytes = flat.numel() * flat.element_size()
            masks = (mask,)
        minimum_bytes = _MIN_HOST_STATE_BYTES if merged is not None else _CHUNK
        if not minimum_bytes <= nbytes <= 16 * _CHUNK or not all(all(mask) for mask in masks):
            return False
        if any(group.get("foreach") is not False or group.get("fused") is not False
               or group.get("differentiable") for group in self.optimizer.param_groups):
            return False

        params = self._trainable
        device = params[0].device
        sizes = [p.numel() for p in params]
        # Aligned spans keep the FP32 additions on the same CPU vector boundaries.
        if any(type(p) is not torch.nn.Parameter or p.device != device or p.dtype != torch.float32
               or p.is_nested or p.layout != torch.strided or not p.is_contiguous() or p.storage_offset()
               or p.is_neg() or p.is_conj() or any(getattr(p, "names", ()) or ()) or not size or size % 32
               for p, size in zip(params, sizes)):
            return False
        if merged is None:
            parts = [(head["mask"], data, n / total) for (head, data), n in zip(messages, counts)]
        try:
            if merged is None:
                _, flat = self._sum_gradients(parts)
            pieces = self._split_copy(flat.to(device), sizes)
            # Split copies have independent storage. Detach removes the temporary shape view.
            grads = [piece.view(p.shape).detach() for p, piece in zip(params, pieces)]
        except (NotImplementedError, MemoryError, getattr(torch, "OutOfMemoryError", MemoryError)):
            return False
        except RuntimeError as exc:
            message = str(exc)
            if not (message.startswith("MPS backend out of memory")
                    or device.type == "cuda" and message.startswith("CUDA out of memory.")):
                raise
            return False
        for p, grad in zip(params, grads):
            p.grad = grad
        return True

    def _sum_gradients(self, parts):
        torch = self.torch
        sizes = [p.numel() for p in self._trainable]
        for mask, data, _ in parts:
            if len(mask) != len(sizes):
                raise ValueError("Unexpected hybrid gradient mask")
            nbytes = data.numel() * 4 if torch.is_tensor(data) else len(data)
            if nbytes != 4 * sum(n for n, used in zip(sizes, mask) if used):
                raise ValueError("Unexpected hybrid gradient byte count")
        union = [any(mask[j] for mask, _, _ in parts) for j in range(len(sizes))]
        merged = torch.zeros(sum(n for n, used in zip(sizes, union) if used),
                             dtype=torch.float32, device="cpu")
        for mask, data, scale in parts:
            if not any(mask):
                continue
            if torch.is_tensor(data):
                buf = data
            else:
                buf = self._gradient_source(data, borrow_slot=True)
            try:
                if mask == union:
                    merged.add_(buf, alpha=scale)
                    continue
                src = dst = 0
                for n, used, included in zip(sizes, mask, union):
                    if used:
                        merged[dst:dst + n].add_(buf[src:src + n], alpha=scale)
                        src += n
                    if included:
                        dst += n
            finally:
                # Release the tensor before ExitStack releases a borrowed shared-memory view.
                del buf
        return union, merged

    def _pack_group(self, messages):
        for _, (head, _) in messages:
            if "error" in head:
                raise RuntimeError(head["error"])
        pending_uplink = self._pending_uplink is not None
        if pending_uplink and any(head.get(_UPLINK_COUNTS) != self._host_counts for _, (head, _) in messages):
            raise ValueError("Workers disagree on the uplink sample plan")
        proof = getattr(self, "_first_batch_calibration_proof", None)
        ranges = None
        if proof is not None:
            ranges = [head.get(_first_batch_pilot.RANGES) for _, (head, _) in messages]
            if any(not _matches_first_batch_ranges(actual, proof[rank])
                   for actual, (rank, _) in zip(ranges, messages)):
                raise ValueError("Host ranks disagree on first-batch calibration coverage")
        first = messages[0][1][0]
        total, trainable = first["total"], first["trainable"]
        tokens = total_tokens([head for _, (head, _) in messages])
        records, parts, resets = [], [], []
        for i, (h, data) in messages:
            if h["total"] != total or h["trainable"] != trainable:
                raise ValueError("Host ranks disagree on batch size or trainable parameters")
            records.append((i, h["n"], h["loss"], h["seconds"], len(data)))
            if h.get("team_changed"):
                resets.append(i)
            scale = 1. if tokens is not None else (h["n"] / total if total else 0.)
            parts.append((h["mask"], data, scale))
        mask, weighted = self._sum_gradients(parts)
        header = dict(members=records, total=total, trainable=trainable, mask=mask)
        if tokens is not None:
            header["valid_tokens"] = tokens
        if ranges is not None:
            header[_first_batch_pilot.RANGES] = ranges
        if self._route_feedback:
            challengers = [rank for rank, (head, _) in messages if head.get("route_challenger") is True]
            if challengers:
                header["route_challengers"] = challengers
        if self._gradient_grant is not None:
            header[_gradient_uplink.COMPLETE] = all(
                h["n"] > 0 and len(data) == self._uplink_bytes
                and _gradient_uplink.complete_mask(h["mask"], self._gradient_mask_size)
                for _, (h, data) in messages)
        if self._block8_active and total:
            header[_quantized_weight.STEP_ELIGIBLE] = all(
                h.get(_quantized_weight.STEP_ELIGIBLE) is True for _, (h, _) in messages)
        if self._slow_probe_enabled:
            header["probe_caps"] = [h.get("probe_cap") for _, (h, _) in messages]
        if getattr(self, "_cpu_cap_feedback", None) is not None:
            offers = [h.get(_cpu_cap_rate.SHAPE) for _, (h, _) in messages]
            if any(offer is not None for offer in offers):
                header[_cpu_cap_rate.SHAPE] = offers
        if self._wide_uplink is not None:
            header[_wide_uplink.SHAPE] = [h[_wide_uplink.SHAPE] for _, (h, _) in messages]
        key = _warm_allocation.CAPABILITY
        if any(key in h for _, (h, _) in messages):
            header[key] = [h.get(key) for _, (h, _) in messages]
        if pending_uplink:
            header[_UPLINK_COUNTS] = self._host_counts
        if self._uplink_tail_rank is not None and self._uplink_wake:
            shapes = [h.get(_UPLINK_SHAPE) for _, (h, _) in messages]
            if all(shape is not None for shape in shapes):
                header[_UPLINK_SHAPE] = shapes
        if resets:
            header["changed_cpu_teams"] = resets
        return header, weighted if self.rank == 0 else _tensor_bytes(weighted)

    def _finish_groups(self, reports, *, streamed=None):
        for head, _ in reports:
            if "error" in head:
                raise RuntimeError(head["error"])
        ref = reports[0][0]
        total = ref["total"]
        counts = self._host_counts
        times = [0.] * self.world_size
        losses = [0.] * self.world_size
        parts, resets = [], []
        challengers = []
        if self._slow_probe_enabled:
            caps = [None] * self.world_size
        cap_shapes = [None] * self.world_size if getattr(self, "_cpu_cap_feedback", None) is not None else None
        warm_key = _warm_allocation.CAPABILITY
        warm_offers = [None] * self.world_size if getattr(self, "_warm_allocation_rank", None) is not None else None
        pending_uplink = getattr(self, "_pending_uplink", None) is not None
        proof = getattr(self, "_first_batch_calibration_proof", None)
        flat_bytes = host_bytes = remote_members = 0
        for group_index, ((h, data), members) in enumerate(zip(reports, self._groups)):
            if proof is not None:
                ranges = h.get(_first_batch_pilot.RANGES)
                if (type(ranges) is not list or len(ranges) != len(members)
                        or any(not _matches_first_batch_ranges(actual, proof[rank])
                               for actual, rank in zip(ranges, members))):
                    raise ValueError("Workers disagree on first-batch calibration coverage")
            if h["total"] != total or h["trainable"] != ref["trainable"]:
                raise ValueError("Workers disagree on batch size or trainable parameters")
            if [entry[0] for entry in h["members"]] != members:
                raise ValueError("Unexpected hybrid host membership")
            if pending_uplink and h.get(_UPLINK_COUNTS) != counts:
                raise ValueError("Workers disagree on the uplink sample plan")
            if self._slow_probe_enabled:
                group_caps = h.get("probe_caps")
                if isinstance(group_caps, list) and len(group_caps) == len(members):
                    for i, cap in zip(members, group_caps):
                        caps[i] = cap
            if cap_shapes is not None:
                offers = h.get(_cpu_cap_rate.SHAPE)
                if type(offers) is list and len(offers) == len(members):
                    for i, offer in zip(members, offers):
                        cap_shapes[i] = offer
            if warm_offers is not None and warm_key in h:
                offers = h[warm_key]
                if not isinstance(offers, list) or len(offers) != len(members):
                    raise ValueError("Unexpected warm allocation host membership")
                for i, offer in zip(members, offers):
                    warm_offers[i] = offer
            for i, n, loss, elapsed, length in h["members"]:
                if n != counts[i]:
                    raise ValueError("Workers disagree on assigned samples")
                times[i] = elapsed
                losses[i] = loss
                if group_index:
                    flat_bytes += length
                    remote_members += 1
            resets.extend(h.get("changed_cpu_teams", ()))
            if self._route_feedback:
                group_challengers = h.get("route_challengers", ())
                if (not isinstance(group_challengers, (list, tuple))
                        or any(type(i) is not int or i not in members for i in group_challengers)
                        or len(set(group_challengers)) != len(group_challengers)):
                    raise ValueError("Unexpected operator challenger host membership")
                challengers.extend(group_challengers)
            if group_index:
                host_bytes += data if streamed is not None else len(data)
            if streamed is None:
                parts.append((h["mask"], data, 1.))
        warm = self._collect_warm_allocation(warm_offers, counts) if warm_offers is not None else None
        tokens = total_tokens([header for header, _ in reports])
        denominator = total if tokens is None else tokens
        mean_loss = _weighted_loss(losses, counts if tokens is None else [1] * self.world_size, denominator)
        mask, flat = streamed if streamed is not None else self._sum_gradients(parts)
        if tokens:
            flat.div_(tokens)
        if self._split_copy is None or not self._install_dense_gradients(None, counts, total, merged=(mask, flat)):
            offset = 0
            for p, used in zip(self._trainable, mask):
                if used:
                    p.grad = flat[offset:offset + p.numel()].view(p.shape).to(p.device, p.dtype)
                    offset += p.numel()
                else:
                    p.grad = None
        if denominator:
            self._update_optimizer()
        weights = self._weights()
        traffic = dict(remote_gradient_payload_bytes=host_bytes,
                       direct_remote_gradient_payload_bytes=flat_bytes,
                       remote_weight_payload_bytes=len(weights) * (len(self._groups) - 1),
                       direct_remote_weight_payload_bytes=len(weights) * remote_members)
        if streamed is not None:
            traffic["streamed_gradient_groups"] = sum(length > 0 for _, length in reports[1:])
        result = dict(times_s=times, loss=mean_loss, transport=traffic)
        if tokens is not None:
            result["valid_tokens"] = tokens
        if challengers:
            result["route_challengers"] = challengers
        if self._slow_probe_enabled:
            result["probe_caps"] = caps
        if cap_shapes is not None:
            shape = _cpu_cap_rate.common_shape(cap_shapes)
            if shape is not None:
                result[_cpu_cap_rate.SHAPE] = shape
        if resets:
            result["changed_cpu_teams"] = resets
        if warm is not None:
            result[warm_key] = warm
        return result, weights

    def _publish_local(self, key, header, data):
        try:
            self._local.publish(key, header, data)
        except Exception as exc:
            # Even a failed writer must publish its terminal control record.
            message = f"rank {self.rank} failed to publish local data: {type(exc).__name__}: {exc}"
            record = json.dumps([{"error": message}, 0])
            if self._local.signals is None:
                self.store.set(key, record)
            else:
                with suppress(Exception):
                    self._local.signals.set(key, record)
                return message

    def _read_local(self, key, sender, *, can_borrow=None):
        try:
            return self._local.read(key, sender, can_borrow=can_borrow)
        except Exception as exc:
            # A reader-side failure may happen before the sender published its notification.
            if self._local.signals is None:
                self.store.wait([key])
            message = f"rank {self.rank} failed to read data from rank {sender}: {type(exc).__name__}: {exc}"
            return {"error": message}, b""

    def _retire_local(self, key):
        signals = self._local.signals
        try:
            if signals is None:
                self.store.delete_key(key)
            elif not signals.delete_key(key):
                raise RuntimeError("local notification was not consumed")
        except Exception as exc:
            if signals is None:
                # The sole reader has consumed the notification, so a retry is safe.
                with suppress(Exception):
                    self.store.delete_key(key)
            return f"rank {self.rank} could not retire local notification: {exc}"

    def _full_uplink(self, header, payload_bytes):
        return (_gradient_uplink.MARKER not in header
                and _exact_group_gradient.MARKER not in header
                and payload_bytes == self._uplink_bytes and header.get("total", 0) >= self.world_size
                and bool(header.get("mask")) and all(used is True for used in header["mask"])
                and all(n > 0 for _, n, *_ in header["members"])
                and all(type(cap) is int and cap > 0 for cap in header["probe_caps"]))

    def _gradient_complete(self, header):
        members = header.get("members")
        return (header.get(_gradient_uplink.COMPLETE) is True
                and _gradient_uplink.matching_trainable(header.get("trainable"), self._gradient_trainable)
                and _gradient_uplink.complete_mask(header.get("mask"), self._gradient_mask_size)
                and type(members) is list and bool(members)
                and all(type(entry) in (list, tuple) and len(entry) == 5
                        and type(entry[1]) is int and entry[1] > 0 and type(entry[4]) is int
                        and entry[4] == self._uplink_bytes for entry in members))

    def _receive_gradient(self, reports, phase):
        header, payload = reports[1]
        remote = self._groups[1][0]
        wire = dict(rank=remote, mode="raw-fp32", bytes=len(payload), decoded_bytes=len(payload))
        if _gradient_uplink.MARKER in header:
            marker = header[_gradient_uplink.MARKER]
            if (type(marker) is not int or marker != phase or not self._gradient_grant.allows(phase)
                    or _UPLINK_SAMPLE in header or not self._gradient_complete(header)):
                raise ValueError("Unnegotiated or ineligible grouped BF16 gradient")
            decoded, checksum = _gradient_uplink.decode(
                self._gradient_backend, phase, remote, self._uplink_bytes, payload)
            reports[1] = header, decoded
            wire.update(mode="bf16", decoded_bytes=len(decoded), checksum=checksum)
        return wire

    def _publish_uplink(self, key, header, payload, phase):
        sender = self._uplink_sender
        full_raw = self._full_uplink(header, len(payload))
        grant = self._gradient_grant
        wide = self._wide_uplink
        dual = getattr(self, "_dual_wide", None)
        if dual is not None and "error" not in header:
            dual.offer(header)
            if (full_raw and dual.allows(phase, self.rank)
                    and not (header.get("changed_cpu_teams") or header.get("route_challengers"))):
                try:
                    sent = _wide_gradient.publish(self.store, key, header, payload, dual.codec,
                                                  phase=phase, chunk_bytes=_CHUNK, version=2)
                except _wide_gradient.SetupError:
                    pass  # The descriptor was never attempted, so RAW is still safe.
                else:
                    if sent.error is None:
                        dual.sent(_dual_wide.Peer("few2", sent.wire_bytes, sent.count, sent.seal, sent.encode_s),
                                  sent.publish_s)
                    return False, None, True, None
        self._exact_write_staged = None
        if (full_raw and self._exact_gradient_codec is not None and self._exact_permitted
                and not header.get("changed_cpu_teams")):
            packet, encode_s = _exact_group_gradient.encode(self._exact_gradient_codec, payload)
            if packet is not None and len(packet) + 160 < len(payload):
                header[_exact_group_gradient.MARKER] = [phase, len(payload), encode_s]
                if self._exact_write_committed is not None:
                    header[_exact_group_gradient.RECEIPT] = self._exact_write_committed
                sample = self._exact_basis == _EXACT_SENDER or self._exact_permitted % 2 == 0
                started = time.perf_counter() if sample else None
                _, error = self._publish_frame(self._group_gradient_put, key, header, packet, content="gradients")
                if error is not None:
                    return False, None, False, None
                confirmed = self._confirmed_upload(key, started)
                if confirmed is not None:
                    self._exact_write_staged = [phase, len(packet), confirmed]
                return False, None, False, None
        if grant is not None and self._gradient_receipt is not None and "error" not in header:
            header[_gradient_uplink.RECEIPT] = self._gradient_receipt.to_wire()
        if (grant is not None and grant.allows(phase) and full_raw and self._gradient_complete(header)
                and not header.get("changed_cpu_teams")):
            sample = grant.samples(phase)
            encode_started = time.perf_counter() if sample else None
            try:
                encoded = _gradient_uplink.encode(self._gradient_backend, phase, self.rank, payload)
            except (MemoryError, ValueError, OSError, ArithmeticError):
                pass  # Keep the ordinary RAW frame when BF16 conversion is unavailable for it.
            else:
                header[_gradient_uplink.MARKER] = phase
                started = time.perf_counter() if sample else None
                _, error = self._publish_frame(self._group_gradient_put, key, header, encoded, content="gradients")
                if error is not None:
                    return False, None, False, None
                confirmed = self._confirmed_upload(key, started)
                measurement = None if confirmed is None else _gradient_uplink.Receipt(
                    phase, len(encoded), _gradient_uplink.body_seal(encoded), started-encode_started, confirmed)
                return False, None, True, measurement
        offer = sender.offer(phase) if full_raw or wide is not None else None
        wide_context = None
        if wide is not None and "error" not in header:
            wide.evidence(phase, header, offer)
            if full_raw and not (header.get("changed_cpu_teams") or header.get("route_challengers")):
                wide_context, _ = _wide_uplink.context((header,))
                if wide.allows(phase) and wide.comparable_sender(wide_context):
                    try:
                        sent = _wide_gradient.publish(self.store, key, header, payload, wide.codec,
                                                      phase=phase, chunk_bytes=_CHUNK, version=wide.version)
                    except _wide_gradient.SetupError:
                        pass  # No early descriptor was issued. The same generation can use RAW.
                    else:
                        if sent.error is None:
                            wide.sent(phase, _wide_uplink.FEW1, sent.wire_bytes, sent.count, sent.publish_s,
                                      seal=sent.seal, encode=sent.encode_s, context=wide_context)
                        return False, None, True, None
        if full_raw:
            if offer is not None:
                header[_UPLINK_SAMPLE] = offer
        force_raw = wide is not None and wide.force_raw_sample
        started = time.perf_counter() if full_raw and sender.due(
            phase, wake=self._uplink_wake, force=force_raw) else None
        publication_started = time.perf_counter() if wide_context is not None and started is None else started
        dual_started = time.perf_counter() if dual is not None and full_raw else None
        count, error = self._publish_frame(self._group_gradient_put, key, header, payload, content="gradients")
        if error is not None:
            return False, None, False, None
        confirm_transition = False
        if dual_started is not None:
            dual_elapsed = time.perf_counter() - dual_started
            dual.sent(_dual_wide.Peer("raw", len(payload), count), dual_elapsed)
            if (started is None and "error" not in header
                    and not (header.get("changed_cpu_teams") or header.get("route_challengers"))
                    and sender.confirm_transition(phase, dual_elapsed)):
                started = dual_started
                confirm_transition = True
        confirmed = self._confirmed_upload(key, started)
        if wide_context is not None:
            wide.sent(phase, _wide_uplink.RAW, len(payload), count, time.perf_counter() - publication_started,
                      context=wide_context)
        receipt = None if confirmed is None else _uplink_dispatch.Receipt(
            phase, len(payload), confirmed, transition=confirm_transition)
        return full_raw, receipt, False, None

    def _confirmed_upload(self, key, started):
        if started is None:
            return None
        try:
            present = self.store.check([key])
        except (RuntimeError, OSError):
            return None
        # False also confirms ordered execution when the reader retired the key.
        return time.perf_counter() - started if type(present) is bool else None

    def _receive_exact_gradient(self, reports, phase):
        if any("error" in header for header, _ in reports):
            return None
        exact = [i for i, (header, _) in enumerate(reports) if _exact_group_gradient.MARKER in header]
        if not exact:
            return None
        if (exact != [1] or len(reports) != 2 or self._exact_gradient_codec is None
                or not self._exact_policy.remaining):
            raise ValueError("Unnegotiated exact grouped gradient")
        header, packet = reports[1]
        marker = header[_exact_group_gradient.MARKER]
        _exact_group_gradient.validate_marker(marker, phase, self._uplink_bytes)
        if (_UPLINK_SAMPLE in header or _gradient_uplink.MARKER in header
                or header.get("trainable") != reports[0][0].get("trainable")
                or not _gradient_uplink.complete_mask(header.get("mask"), len(self._trainable))
                or sum(parameter.numel() for parameter in self._trainable) * 4 != self._uplink_bytes):
            raise ValueError("Exact grouped gradient disagrees with the local layout")
        started = time.perf_counter()
        data = self._exact_gradient_codec.unpack(packet, self._uplink_bytes)
        elapsed = time.perf_counter() - started
        reports[1] = header, data
        return dict(rank=self._groups[1][0], mode=_exact_group_gradient.MODE, bytes=len(packet),
                    decoded_bytes=len(data), encode_s=marker[2], decode_s=elapsed)

    def _exchange_grouped(self, phase, local):
        base = f"{self.prefix}/{phase}"
        result_key = base + "/result"
        leader = self.rank == self._leader
        link = self._weight_link
        frame = None
        owner = self._retire_body_owner
        retirement = self._retire_bodies
        counts = [] if owner is not None and self.rank == 0 else None
        delegate = False
        control_grant = None
        seen_for_cleanup = failure = local_error = None
        publication = control_s = publication_started = next_publication_wake = None
        dispatcher, sender = self._uplink_dispatcher, self._uplink_sender
        uplink_phase = int(phase) if dispatcher is not None or sender is not None else None
        wide_uplink = dispatcher is not None and not _uplink_dispatch.supported_compression_size(self._uplink_bytes)
        latency_enabled = wide_uplink and getattr(self, "_group_latency", None) is not None
        latency_ready = latency_manifest_wait = latency_last_read = None
        root_started = time.perf_counter() if dispatcher is not None else None
        uplink_decision = uplink_sample = uplink_published = uplink_ack_done = None
        gradient_grant, next_grant = self._gradient_grant, None
        wide = self._wide_uplink
        wide_policy = wide_mode = wide_decoded = wide_ack = wide_input = None
        dual = getattr(self, "_dual_wide", None)
        dual_mode = dual_policy = dual_ack = None
        dual_reads, dual_inputs = [], []
        wide_budget = staged_handoff = None
        force_wide_raw = False
        exact_next = exact_permission = exact_basis = exact_wire = exact_fast_writer = None
        uplink_compressed, bf16_sample = False, None
        prefetch = self._gradient_prefetch
        gradient_clock = [] if prefetch is not None else None
        ahead = None
        staged_receiver_budget = None
        borrowed_weights = None
        aborted_inputs = None
        try:
            if prefetch is not None:
                ahead = prefetch.start(_get, f"{base}/host{prefetch.rank}", gradient_clock)
            try:
                mine = local()
            except _first_batch_pilot.PilotError as error:
                if error.stage != "suffix":
                    raise
                mine = (dict(error=str(error)), b"")
            except Exception as e:
                mine = (dict(error=f"rank {self.rank}: {type(e).__name__}: {e}"), b"")
            if not leader:
                local_error = self._publish_local(f"{base}/local/input-{self.rank}", *mine)
                key = f"{base}/local/result-{self._leader}"
                meta, weights = self._read_local(key, self._leader, can_borrow=self._can_apply_weight_buffer)
                if type(weights) is memoryview:
                    borrowed_weights = weights
                if self._local.signals is not None:
                    retire_error = self._retire_local(key)
                    local_error = local_error or retire_error
            else:
                messages = [(self.rank, mine)]
                with ExitStack() as borrowed:
                    for i in self._members[1:]:
                        key = f"{base}/local/input-{i}"
                        header, data = self._read_local(key, i, can_borrow=self._can_reduce_gradient_buffer)
                        if type(data) is memoryview:
                            borrowed.callback(data.release)
                        retire_error = self._retire_local(key)
                        if retire_error and "error" not in header:
                            header, data = {"error": retire_error}, b""
                        messages.append((i, (header, data)))
                    try:
                        packed = self._pack_group(messages)
                        if latency_enabled and packed[1].numel() * 4 == self._uplink_bytes:
                            latency_ready = time.perf_counter()
                    except Exception as e:
                        packed = (dict(error=f"host leader {self.rank}: {e}"), b"")
                if self.rank:
                    if self.rank == owner:
                        try:
                            receipt = retirement.retire()
                            if receipt is not None:
                                packed[0]["retired_bodies"] = receipt
                        except Exception as exc:
                            if "error" not in packed[0]:
                                packed = (dict(error=f"host leader {self.rank} could not retire numeric frames: {exc}"), b"")
                    if link is not None and "error" not in packed[0]:
                        packed[0]["weight_offer"] = link.offer()
                    key = f"{base}/host{self.rank}"
                    if sender is None:
                        self._publish_frame(self._group_gradient_put, key, *packed, content="gradients")
                    else:
                        full_raw, uplink_sample, uplink_compressed, bf16_sample = self._publish_uplink(
                            key, *packed, uplink_phase)
                    try:
                        if link is None:
                            meta, weights, result_count = _get(self.store, result_key, None, phase)
                        else:
                            size = sum(t.numel() * t.element_size() for t in self._state)
                            meta, weights, result_count = _get(
                                self.store, result_key, link, phase, weight_size=size,
                                batch_weight_chunks=self._batch_weight_chunks, weight_prefetch=self._weight_prefetch,
                                weight_window_chunks=self._weight_window_chunks)
                        if owner is not None and "error" not in meta:
                            retire_counts = meta.pop("retire_counts", None)
                            if self.rank == owner and retire_counts is not None:
                                # This generation cannot be retired until the successful next step begins.
                                grant, controls = (control_frames(base, self.world_size)
                                                   if self._retire_controls else (None, ()))
                                retirement.remember(phase, base, self._retire_body_sources, retire_counts,
                                                    result_count, controls=controls, grant=grant)
                        if link is not None and "error" not in meta:
                            frame = meta.pop("weight_frame")
                        if self._exact_gradient_codec is not None and "error" not in meta:
                            grant_wire = meta[_exact_group_gradient.GRANT]
                            exact_permission = _exact_group_gradient.permission(grant_wire)
                            exact_basis = grant_wire[1]
                    except Exception as exc:
                        meta, weights = {"error": f"rank {self.rank} could not receive weights: {exc}"}, b""
                else:
                    accumulator = None
                    if (self._batch_gradient_chunks and len(self._groups) > 1 and (dispatcher is None or wide_uplink)
                            and prefetch is None and "error" not in packed[0]
                            and packed[1].numel() * 4 > 64 * _CHUNK and all(packed[0]["mask"])):
                        sizes = [parameter.numel() for parameter in self._trainable]
                        accumulator = _stream_gradient.Accumulator(self.torch, sizes, packed[1], _CHUNK)
                        packed = packed[0], 0
                        messages = mine = data = None
                    reports = [packed]
                    wide_local_ready = time.perf_counter() - root_started if wide is not None or dual is not None else None
                    root_group_ready = time.perf_counter() if ahead is not None and self._receiver_budget else None
                    received_ahead = False
                    remote_groups = self._groups[1:]
                    keys = [f"{base}/host{members[0]}" for members in remote_groups]
                    manifests = paired = None
                    wide_options = None
                    if dual is not None or wide is not None:
                        wide_options = dict(phase=uplink_phase, raw_bytes=self._uplink_bytes, chunk_bytes=_CHUNK,
                                            max_chunks=self._batch_gradient_chunks, mask_size=len(self._trainable),
                                            forbidden_markers=(_UPLINK_SAMPLE, _gradient_uplink.MARKER,
                                                               _exact_group_gradient.MARKER))
                    # Streams, speculative reads and delegated retirement have their own completion rules.
                    abort_on_input_error = (accumulator is None and wide_options is None and ahead is None
                                            and counts is None)
                    worker_failed = False
                    unread_index = 0
                    unread_count = None
                    try:
                        if abort_on_input_error and "error" in packed[0]:
                            worker_failed = True
                            raise RuntimeError(packed[0]["error"])
                        if (dual is not None and len(keys) == 2 and latency_ready is None
                                and type(accumulator) is _stream_gradient.Accumulator
                                and accumulator.words * 4 == self._uplink_bytes
                                and accumulator.chunk_size * 4 >= _wide_gradient.BLOCK_BYTES
                                and all(dual.allows(uplink_phase, members[0]) for members in remote_groups)
                                and self._can_reduce_gradient_buffer()
                                and callable(getattr(self.store, "clone", None))
                                and callable(getattr(self.store, "multi_get", None))):
                            try:
                                descriptors = self.store.multi_get(keys)
                            except NotImplementedError:
                                descriptors = ()
                            if len(descriptors) == len(keys):
                                manifests = descriptors
                            if (manifests is not None and all(
                                    type(manifest) is bytes and manifest[:1] == _wide_gradient.DESCRIPTOR_MARKER
                                    for manifest in manifests)):
                                reader = dual.striped_receiver(self.store)
                                if reader:
                                    paired = reader.receive(keys, manifests, accumulator, dual.codec, **wide_options)
                        for index, (members, key) in enumerate(zip(remote_groups, keys, strict=True)):
                            unread_count = None
                            manifest = (manifests[index] if manifests is not None else
                                        self.store.get(key) if wide_options is not None else None)
                            dual_decoded = None
                            read_chunks = _get_gradient_chunks
                            if latency_ready is not None and accumulator is not None and wide is None:
                                # read_group normally fetches this manifest before consuming its body.
                                started = time.perf_counter()
                                manifest = self.store.get(key)
                                latency_manifest_wait = time.perf_counter() - started
                                latency_last_read = []
                                read_chunks = partial(_get_gradient_chunks, last_read=latency_last_read)
                            incoming = prefetch.finish(ahead, gradient_clock) if ahead is not None else None
                            received_ahead = incoming is not None
                            if paired is not None or (manifest is not None and manifest[:1] == _wide_gradient.DESCRIPTOR_MARKER):
                                if paired is not None:
                                    h, data, nchunks, decoded = paired[index]
                                else:
                                    codec = dual.codec if dual is not None else wide.codec
                                    version = 2 if dual is not None else wide.version
                                    authorized = (dual.allows(uplink_phase, members[0]) if dual is not None
                                                  else wide.allows(uplink_phase))
                                    digest_ahead = (dual.digest_ahead if dual is not None and self._can_reduce_gradient_buffer()
                                                    else None)
                                    h, data, nchunks, decoded = _wide_gradient.receive(
                                        self.store, key, manifest, accumulator, codec, authorized=authorized,
                                        version=version, lookahead=digest_ahead, **wide_options)
                                incoming = h, data, nchunks
                                if dual is not None:
                                    dual_inputs.append((key, nchunks))
                                    dual_decoded = decoded
                                else:
                                    wide_input = key, nchunks
                                    wide_decoded = decoded
                            elif accumulator is not None:
                                incoming = _stream_gradient.read_group(
                                    accumulator, self.store, key, self._batch_gradient_chunks, read_chunks,
                                    _frame_header, (_gradient_uplink.MARKER, _exact_group_gradient.MARKER,
                                                    _wide_gradient.MARKER, _wide_gradient.MARKER_V2), manifest=manifest)
                            elif incoming is None:
                                incoming = _get(self.store, key, batch_gradient_chunks=self._batch_gradient_chunks,
                                                gradient_clock=gradient_clock, manifest=manifest)
                            h, data, nchunks = incoming
                            unread_count = nchunks
                            if dual is not None:
                                if (accumulator is None and dual_decoded is None
                                        and (_wide_gradient.MARKER in h or _wide_gradient.MARKER_V2 in h)):
                                    h, data = {"error": "Unnegotiated wide grouped gradient"}, b""
                                if dual_decoded is None:
                                    peer = _dual_wide.Peer("raw", data if type(data) is int else len(data), nchunks)
                                else:
                                    peer = _dual_wide.Peer("few2", dual_decoded.wire_bytes, nchunks,
                                                          dual_decoded.seal, dual_decoded.decode_s)
                                dual_reads.append((members[0], peer))
                            if dispatcher is not None and members is self._groups[-1]:
                                gradient_done = time.perf_counter()
                            if counts is None:
                                if wide_input is None and (not dual_inputs or dual_inputs[-1][0] != key):
                                    _delete(self.store, key, nchunks)
                            else:
                                counts.append(nchunks)
                                if members[0] == owner:
                                    receipt = h.pop("retired_bodies", None)
                                    if receipt is not None or "error" not in h:
                                        try:
                                            retirement.acknowledge(receipt)
                                        except ValueError as exc:
                                            h, data = {"error": str(exc)}, b""
                            reports.append((h, data))
                            unread_index = index + 1
                            unread_count = None
                            if abort_on_input_error and "error" in h:
                                worker_failed = True
                                raise RuntimeError(h["error"])
                        if dual is None and wide_decoded is None and any(
                                _wide_gradient.MARKER in h or _wide_gradient.MARKER_V2 in h for h, _ in reports[1:]):
                            raise ValueError("Unnegotiated wide grouped gradient")
                        exact_wire = self._receive_exact_gradient(reports, uplink_phase)
                        if gradient_grant is not None:
                            gradient_wire = self._receive_gradient(reports, uplink_phase)
                            uplink_compressed = gradient_wire["mode"] == "bf16"
                            observed = _gradient_uplink.read_receipt(
                                reports[1][0].get(_gradient_uplink.RECEIPT), uplink_phase, self._gradient_previous)
                            bf16_cost = self._gradient_cost.observe(observed)
                        elif any(_gradient_uplink.MARKER in h for h, _ in reports[1:]):
                            raise ValueError("Unnegotiated grouped BF16 gradient")
                        streamed_wide = wide is not None and accumulator is not None
                        full_raw_hosts = [self._full_uplink(h, data if type(data) is int else len(data))
                                          for h, data in reports[1:]] if dispatcher is not None else []
                        if dual is not None:
                            full_raw_hosts = [plain and peer.mode == "raw" for plain, (_, peer)
                                              in zip(full_raw_hosts, dual_reads, strict=True)]
                        active_context = placement = None
                        if (streamed_wide and full_raw_hosts == [True]
                                and self._full_uplink(reports[0][0], self._uplink_bytes)):
                            active_context, placement = _wide_uplink.context([h for h, _ in reports])
                        if accumulator is None:
                            meta, weights = self._finish_groups(reports)
                        else:
                            streamed = reports[0][0]["mask"], accumulator.value
                            accumulator = None
                            meta, weights = self._finish_groups(reports, streamed=streamed)
                        if paired is not None:
                            meta["transport"]["striped_gradient_groups"] = len(paired)
                        if exact_wire is not None:
                            meta["gradient_wire"] = [exact_wire]
                            meta["transport"]["remote_gradient_payload_bytes"] = exact_wire["bytes"]
                        if wide_decoded is not None:
                            uplink_compressed = True
                            meta["gradient_wire"] = [dict(rank=self._groups[1][0], mode=wide.transport_mode,
                                                          bytes=wide_decoded.wire_bytes, decoded_bytes=self._uplink_bytes,
                                                          decode_s=wide_decoded.decode_s)]
                            meta["transport"]["remote_gradient_payload_bytes"] = wide_decoded.wire_bytes
                        if dispatcher is not None:
                            compute_s = max(meta["times_s"])
                            # Large streamed frames interleave reads and root CPU accumulation.
                            # Use the ordered sender receipts until a wire-only root timer exists.
                            gradient_s = None if wide_uplink else gradient_done - root_started - compute_s
                            probe = self._slow_probe_state
                            precedence = bool(probe.probe or probe.recovery or meta.get("changed_cpu_teams")
                                              or meta.get("route_challengers"))
                            dual_delay = {}
                            if dual is not None:
                                shape = meta.get(_cpu_cap_rate.SHAPE)
                                observed_caps = meta["probe_caps"]
                                dual_context = None
                                peers = tuple(peer for _, peer in dual_reads)
                                if (not precedence and shape is not None and shape[0] == shape[1]
                                        and all(observed_caps) and all(raw or peer.mode == "few2"
                                                                      for raw, peer in zip(full_raw_hosts, peers, strict=True))):
                                    dual_context = shape[0], tuple(observed_caps), sum(self._host_counts)
                                dual.received(peers, tuple(h.get(_dual_wide.EVIDENCE) for h, _ in reports[1:]),
                                              dual_context, gradient_done - root_started, compute_s, wide_local_ready)
                                dual_context = dual.current.context
                                authorized, dual_policy = dual.prepare(uplink_phase, dual_context)
                                coded = [peer.mode == "few2" for peer in peers]
                                if (dual_context is not None and dual.previous is not None
                                        and dual.previous.context == dual_context
                                        and (all(coded) if dual.lanes is None else any(coded))
                                        and dual_policy.reason != "fast_link_raw_recheck"):
                                    # Keep the last RAW estimate's original expiry during an acknowledged-format transition.
                                    dual_delay["verified_dual_few2"] = True
                                meta[dual.grant_key] = [uplink_phase + 1, authorized]
                                meta["gradient_wire"] = [
                                    dict(rank=rank, mode=_wide_gradient.MODE_V2 if peer.mode == "few2" else "raw-fp32",
                                         bytes=peer.wire_bytes, decode_s=peer.seconds,
                                         decoded_bytes=self._uplink_bytes if peer.mode == "few2" else peer.wire_bytes)
                                    for rank, peer in dual_reads]
                                meta["transport"]["remote_gradient_payload_bytes"] = sum(peer.wire_bytes for peer in peers)
                                meta["dual_gradient_selection"] = dict(phase=uplink_phase, next_few2=bool(authorized),
                                                                       reason=dual_policy.reason)
                                if dual.lanes is not None:
                                    meta["dual_gradient_selection"]["next_few2_ranks"] = dual.grant_ranks(authorized)
                            if wide is not None:
                                if precedence:
                                    active_context = None
                                if active_context is not None:
                                    wide.received(uplink_phase, nchunks, wide_decoded, gradient_done - root_started,
                                                  active_context,
                                                  local_ready=wide_local_ready if placement is not None else None,
                                                  local_placement=placement)
                                wide_evidence = reports[1][0].get(wide.evidence_key)
                                wide_policy = wide.prepare(uplink_phase, wide_evidence, active_context)
                                next_mode = wide.wire_mode(wide_policy.mode)
                                meta[wide.grant_key] = [uplink_phase + 1, next_mode]
                                meta["gradient_selection"] = dict(
                                    phase=uplink_phase, granted=wide.allows(uplink_phase),
                                    next_mode=next_mode, reason=wide_policy.reason,
                                    local_ready_s=wide_local_ready)
                                if wide_decoded is not None:
                                    full_raw_hosts = [False]
                            uplink_decision = dispatcher.prepare(
                                uplink_phase, [h.get(_UPLINK_SAMPLE) for h, _ in reports[1:]],
                                full_raw_hosts,
                                prior_clock=self._uplink_clock, compute_s=compute_s, gradient_residual_s=gradient_s,
                                precedence=precedence, compressed=uplink_compressed, **dual_delay)
                            if wide is not None:
                                retained = (dispatcher.retained_raw_delay(uplink_phase + 1)
                                            if wide_decoded is not None else sum(uplink_decision.delays))
                                wide_budget, staged_handoff, request_raw = wide.prepare_handoff(
                                    uplink_phase, wide_evidence, wide_policy,
                                    dispatcher.single_raw, retained, precedence=precedence)
                                if request_raw:
                                    meta[wide.raw_sample_key] = uplink_phase + 1
                            exact_sender_delay = 0.
                            if self._exact_gradient_codec is not None:
                                raw_sample = (gradient_clock[0] if gradient_clock and full_raw_hosts == [True]
                                              else None)
                                writer = (uplink_decision.single_raw.elapsed_s if uplink_decision.confirmed_slow
                                          else None)
                                exact_publication = None
                                if exact_wire is not None:
                                    exact_wire["body_s"] = gradient_clock[0] if gradient_clock else None
                                    exact_publication = _exact_group_gradient.publication(
                                        reports[1][0].get(_exact_group_gradient.RECEIPT), uplink_phase,
                                        self._exact_previous_wire)
                                exact_next, exact_sender_delay = self._exact_policy.advance(
                                    uplink_phase, self._uplink_bytes, raw_sample_s=raw_sample, writer_raw_s=writer,
                                    exact_wire=exact_wire, exact_publish=exact_publication,
                                    eligible=not precedence and (full_raw_hosts == [True] or exact_wire is not None))
                                meta[_exact_group_gradient.GRANT] = [exact_next.remaining, exact_next.basis]
                            # Keep the confirmed raw delay for the first trial. An exact delay is usable
                            # only while another exact frame is authorized.
                            usable_exact_delay = exact_wire is not None and exact_next.remaining > 0
                            reader_delay = 0.
                            receiver = self._receiver_budget
                            if receiver is not None and (received_ahead or receiver.has_sample):
                                staged_receiver_budget = copy(receiver)
                                read = None
                                source = uplink_decision.single_raw
                                sender_fast = (source.phase >= 0 and 1 <= uplink_phase - source.phase <= 4
                                               and not source.slow and 0 < source.elapsed_s <= max(.006, .1 * compute_s))
                                reader_format = exact_wire is not None and self._exact_policy.basis == _EXACT_RECEIVER
                                if reader_format:
                                    if exact_publication is not None:
                                        if exact_publication[2] <= max(.006, .1 * compute_s):
                                            exact_fast_writer = exact_publication[0]
                                    elif (self._exact_policy.remaining % 2 == 0 and self._exact_fast_writer is not None
                                          and uplink_phase - self._exact_fast_writer <= 2):
                                        exact_fast_writer = self._exact_fast_writer
                                reader_wire = reader_format and exact_fast_writer is not None
                                if (received_ahead and root_group_ready is not None and len(gradient_clock) == 4
                                        and not precedence and (full_raw_hosts == [True] and sender_fast or reader_wire)
                                        and not any(uplink_decision.delays)):
                                    _, body_started, body_ended, manifest_requested = gradient_clock
                                    read = _ReceiverRead(uplink_phase, len(reports[1][1]), nchunks,
                                                         tuple(meta.get("probe_caps", ())), tuple(meta["times_s"]),
                                                         body_started, body_ended, root_group_ready,
                                                         manifest_requested_s=manifest_requested,
                                                         mode=exact_wire["mode"] if reader_wire else "raw-fp32",
                                                         wire_bytes=exact_wire["bytes"] if reader_wire else None)
                                reader_delay = staged_receiver_budget.observe(read, committed=True)
                            if gradient_grant is not None:
                                eligible = (not precedence and (uplink_compressed or full_raw_hosts[0])
                                            and all(self._gradient_complete(h) for h, _ in reports))
                                next_grant = gradient_grant.next(
                                    uplink_phase, sent_bf16=uplink_compressed,
                                    eligible=eligible, confirmed_slow=uplink_decision.confirmed_slow)
                                budget = _gradient_uplink.budget(
                                    uplink_phase, next_grant, bf16_cost, dispatcher.single_raw,
                                    uplink_decision.single_raw, uplink_decision, compressed=uplink_compressed,
                                    expiring=gradient_grant.remaining == 1, compute_s=compute_s, eligible=eligible)
                                meta[_gradient_uplink.GRANT] = next_grant.to_wire()
                                meta["gradient_wire"] = [gradient_wire]
                                meta["transport"]["remote_gradient_payload_bytes"] = gradient_wire["bytes"]
                                if budget is not None:
                                    early = uplink_decision.early if budget.source == "native_raw" else None
                                    meta[_UPLINK_PLAN] = [[0., budget.seconds], early]
                                    meta["gradient_budget"] = dict(mode=budget.mode, source_phase=budget.phase,
                                                                   source=budget.source, seconds=budget.seconds)
                            elif exact_sender_delay and usable_exact_delay:
                                meta[_UPLINK_PLAN] = [[0., exact_sender_delay], None]
                            elif wide_budget is not None:
                                meta[_UPLINK_PLAN] = [[0., wide_budget["seconds"]], None]
                                meta["gradient_budget"] = wide_budget
                            elif wide_decoded is not None and not precedence:
                                delay = dispatcher.retained_raw_delay(uplink_phase + 1)
                                if delay:
                                    meta[_UPLINK_PLAN] = [[0., delay], None]
                                    meta["gradient_budget"] = dict(
                                        mode=wide.transport_mode, source="acknowledged_raw",
                                        source_phase=dispatcher.single_raw.phase, seconds=delay)
                            elif any(uplink_decision.delays) and exact_wire is None:
                                meta[_UPLINK_PLAN] = [list(uplink_decision.delays), uplink_decision.early]
                                if uplink_decision.common_tail_s:
                                    meta[_UPLINK_PLAN].append(uplink_decision.common_tail_s)
                                    shape = _uplink_dispatch.tail_context(
                                        [h.get(_UPLINK_SHAPE) for h, _ in reports], self._groups,
                                        self._uplink_tail_rank, uplink_decision.early)
                                    if shape is not None:
                                        meta[_UPLINK_PLAN].append(shape)
                            elif reader_delay and (exact_wire is None or usable_exact_delay):
                                plan = [[0., reader_delay], None]
                                if self._uplink_clock is not None and self._uplink_clock.ack_residual_s:
                                    plan.append(self._uplink_clock.ack_residual_s)
                                meta[_UPLINK_PLAN] = plan
                                meta["gradient_read_budget"] = dict(source_phase=uplink_phase, seconds=reader_delay)
                            if (len(self._groups) == 3 and gradient_s is not None
                                    and _uplink_dispatch.needs_dual_sample(gradient_s, compute_s)):
                                meta[_UPLINK_WAKE] = True
                            clock = self._uplink_clock
                            if (latency_last_read and full_raw_hosts == [True] and not precedence
                                    and _UPLINK_PLAN not in meta and clock is not None
                                    and clock.phase == uplink_phase - 1):
                                meta[_group_latency_balance.OBSERVATION] = _group_latency_balance.encode_timing(
                                    uplink_phase, latency_last_read[0] - latency_ready, latency_manifest_wait,
                                    clock.ack_residual_s, uplink_decision.single_raw)
                    except Exception as exc:
                        message = f"{type(exc).__name__}: {exc}"
                        if unread_index < len(keys):
                            aborted_inputs = keys[unread_index:], unread_count
                            if not worker_failed:
                                message = f"rank 0 could not receive grouped gradients: {message}"
                        meta, weights = {"error": message}, b""
                    if len(self._groups) > 1:
                        wire_header, wire = meta, weights
                        if link is not None and "error" not in meta:
                            try:
                                offers = [header["weight_offer"] for header, _ in reports[1:]]
                                started = time.perf_counter()
                                has_samples = meta.get("valid_tokens", reports[0][0]["total"]) > 0
                                if isinstance(link, _quantized_weight.QuantizedWeightLink):
                                    # Optimizer hooks may have changed root storage after the collective inputs.
                                    if has_samples and not _quantized_weight.parameters_safe_layout(self.torch, self._state):
                                        raise ValueError(_quantized_weight.LAYOUT_ERROR)
                                    complete = (has_samples and all(
                                        h.get(_quantized_weight.STEP_ELIGIBLE) is True
                                        and bool(h["mask"]) and all(h["mask"]) for h, _ in reports)
                                        and _quantized_weight.optimizer_eligible(self.torch, self.optimizer, self._trainable))
                                    frame, wire, info, canonical = link.prepare_update(
                                        phase, weights, offers, has_samples, complete)
                                    if canonical is not weights:
                                        self._load(canonical)
                                        weights = canonical
                                else:
                                    frame, wire, info = link.prepare(phase, weights, offers, has_samples)
                                info["prepare_s"] = time.perf_counter() - started
                                meta["weight_wire"] = info
                                wire_header = dict(meta, weight_frame=frame)
                            except Exception as exc:
                                meta = wire_header = {"error": f"rank 0 could not frame weights: {exc}"}
                                weights = wire = b""
                        if counts is not None:
                            failure = meta.get("error")
                            if failure is None and retirement.accepts(self._retire_body_sources, counts):
                                wire_header = dict(wire_header, retire_counts=counts)
                                delegate = True
                        observe_raw = (self._observe_root_publication and meta.get("error") is None
                                       and frame is not None and frame["mode"] == "raw"
                                       and info["reason"] != "capability_or_size")
                        if observe_raw:
                            check_due = self._publication_wake and link.publication_probe_due(phase, len(wire))
                            publication_started = time.perf_counter()
                        global_chunks, publication_error = self._publish_frame(
                            self._group_weight_put, result_key, wire_header, wire, content="weights")
                        if uplink_decision is not None:
                            uplink_published = time.perf_counter()
                        if publication_error is not None:
                            meta, weights = {"error": publication_error}, b""
                            publication_started = None
                        elif observe_raw and check_due:
                            try:
                                present = self.store.check([result_key])
                            except (RuntimeError, OSError):
                                present = False
                            if present:
                                # Only a successful ordered check supplies a publication sample.
                                publication = (len(wire), time.perf_counter() - publication_started)
                if len(self._members) > 1:
                    local_error = self._publish_local(f"{base}/local/result-{self.rank}", meta, weights)

            # Keep the baseline's global application acknowledgement and terminal errors.
            ack_keys = [f"{base}/ack{i}" for i in range(1, self.world_size)]
            if gradient_grant is not None and "error" not in meta:
                try:
                    next_grant = gradient_grant.accept(int(phase), meta.pop(_gradient_uplink.GRANT, None))
                except ValueError as exc:
                    meta, weights = {"error": f"rank {self.rank} could not accept the next gradient grant: {exc}"}, b""
            if wide is not None and "error" not in meta:
                try:
                    wide_mode = wide.accept(int(phase), meta.pop(wide.grant_key, None))
                    raw_request = meta.pop(wide.raw_sample_key, None)
                    force_wide_raw = (wide.handoff_enabled and wide_mode == _wide_uplink.RAW
                                      and type(raw_request) is int and raw_request == int(phase) + 1)
                except ValueError as exc:
                    meta, weights = {"error": f"rank {self.rank} could not accept the next wide gradient grant: {exc}"}, b""
            if dual is not None and "error" not in meta:
                try:
                    dual_mode = dual.accept(int(phase), meta.pop(dual.grant_key, None))
                except ValueError as exc:
                    meta, weights = {"error": f"rank {self.rank} could not accept the next dual FEW2 grant: {exc}"}, b""
            if owner is not None:
                failure = meta.get("error")
            if self.rank:
                status = meta["error"].encode(errors="backslashreplace") if "error" in meta else self._ack_success
                try:
                    if "error" not in meta:
                        self._load(weights)
                except Exception as e:
                    message = f"rank {self.rank} could not apply weights: {e}"
                    if owner is not None:
                        failure = message
                    status = message.encode(errors="backslashreplace")
                finally:
                    if borrowed_weights is not None:
                        # The leader can reuse the shared slot after the application ACK.
                        borrowed_weights.release()
                        borrowed_weights = None
                if local_error and status == self._ack_success:
                    status = local_error.encode(errors="backslashreplace")
                self.store.set(ack_keys[self.rank - 1], status)
            statuses = self.store.multi_get(ack_keys)
            if wide is not None and dispatcher is not None:
                wide_ack = time.perf_counter() - root_started
            if dual is not None and dispatcher is not None:
                dual_ack = time.perf_counter() - root_started
            if owner is not None and uplink_decision is not None:
                # Measure application separately from cleanup on the Store-side group.
                uplink_ack_done = time.perf_counter()
            if publication_started is not None:
                # Application time bounds publication from above, but is never used as a rate.
                next_publication_wake = time.perf_counter() - publication_started >= len(wire) / 250_000_000
            if owner is not None:
                for status in statuses:
                    if status != self._ack_success:
                        failure = status.decode(errors="replace") or "Unexpected empty hybrid acknowledgement"
                        break
            if leader and len(self._members) > 1 and self._local.signals is None:
                key = f"{base}/local/result-{self.rank}"
                if failure is None:
                    self.store.delete_key(key)
                else:
                    with suppress(Exception):
                        self.store.delete_key(key)
            seen = [f"{base}/seen{i}" for i in range(1, self.world_size)]
            if self.rank:
                self.store.set(seen[self.rank - 1], b"1")
            else:
                self.store.wait(seen)
                if aborted_inputs is not None:
                    pending, count = aborted_inputs
                    # Only now have all writers finished publishing their frames.
                    for key in pending:
                        with suppress(Exception):
                            _discard_frame(self.store, key, count)
                        count = None
                if phase == "0" and self._first_batch_calibration_session is not None:
                    _first_batch_pilot.retire(self, self._first_batch_calibration_session, all_acknowledged=True)
                if wide_input is not None:
                    # An idempotent terminal retry can still be in flight until
                    # the writer observes the result and confirms its application.
                    _delete(self.store, *wide_input)
                for frame_key, frame_chunks in dual_inputs:
                    _delete(self.store, frame_key, frame_chunks)
                if counts is not None:
                    seen_for_cleanup = (*seen, *ack_keys)
                    if failure is not None:
                        raise RuntimeError(failure)
                    if delegate:
                        controls = ()
                        if self._retire_controls:
                            control_grant, controls = control_frames(base, self.world_size)
                        retirement.remember(phase, base, self._retire_body_sources, counts, global_chunks,
                                            controls=controls)
                    else:
                        inputs = ((f"{base}/host{rank}", count)
                                  for rank, count in zip(self._retire_body_sources, counts))
                        delete_frames(self.store, (*inputs, (result_key, global_chunks)))
                    counts = None
                elif len(self._groups) > 1:
                    _delete(self.store, result_key, global_chunks)
                if publication is not None:
                    # Time the first existing control deletion after all applications have finished.
                    started = time.perf_counter()
                    self.store.delete_key(seen[0])
                    control_s = time.perf_counter() - started
                    seen = seen[1:]
                if control_grant is None:
                    for key in (*seen, *ack_keys):
                        self.store.delete_key(key)
                else:
                    self.store.set(control_grant, b"1")
            if owner is None:
                self._check_acks(statuses)
                if "error" in meta:
                    raise RuntimeError(meta["error"])
            elif failure is not None:
                raise RuntimeError(failure)
            if self._local.signals is not None:
                self._local.signals.acknowledged()
            if link is not None:
                link.commit(frame, weights)
                if next_publication_wake is not None:
                    self._publication_wake = next_publication_wake
                if publication is not None:
                    byte_count, confirmed_s = publication
                    link.observed_publication(phase, byte_count, confirmed_s, control_s)
            wake = meta.pop(_UPLINK_WAKE, False)
            if sender is not None:
                compute = max(meta["times_s"]) if uplink_sample is not None else None
                sender.commit(uplink_phase, uplink_sample, compute, full_raw=full_raw, wake=self._uplink_wake,
                              compressed=uplink_compressed, force=wide is not None and wide.force_raw_sample)
                if exact_permission is not None:
                    self._exact_permitted = exact_permission
                    self._exact_basis = exact_basis
                    self._exact_write_committed = self._exact_write_staged
            if sender is not None or self._uplink_tail_rank is not None:
                self._uplink_wake = wake is True
            if uplink_decision is not None:
                dispatcher.commit(uplink_decision)
                if exact_next is not None:
                    self._exact_policy = exact_next
                    self._exact_fast_writer = exact_fast_writer
                    self._exact_previous_wire = (None if exact_wire is None else
                                                 (uplink_phase, exact_wire["bytes"], exact_wire["encode_s"]))
                if staged_receiver_budget is not None:
                    self._receiver_budget = staged_receiver_budget
                previous_ack = self._uplink_clock.ack_residual_s if dispatcher.duplex and self._uplink_clock else None
                ack_done = time.perf_counter() if uplink_ack_done is None else uplink_ack_done
                self._uplink_clock = (None if uplink_compressed or exact_wire is not None else _uplink_dispatch.RootClock(
                    uplink_phase, compute_s, gradient_s, ack_done - uplink_published, previous_ack))
            if next_grant is not None:
                self._gradient_grant = next_grant
                if sender is not None:
                    self._gradient_receipt = bf16_sample
                if dispatcher is not None:
                    self._gradient_previous = ((uplink_phase, gradient_wire["bytes"], gradient_wire["checksum"])
                                               if uplink_compressed and gradient_grant.samples(uplink_phase) else None)
                    self._gradient_cost = bf16_cost
            if wide_mode is not None:
                periodic_weight_refresh = (wide_policy is not None and frame is not None and frame["mode"] == "raw"
                                           and meta.get("weight_wire", {}).get("reason") == "block_periodic_raw")
                wide.commit(wide_mode, policy=wide_policy, ack=wide_ack, handoff=staged_handoff,
                            force_raw_sample=force_wide_raw, periodic_weight_refresh=periodic_weight_refresh)
            if dual_mode is not None:
                dual.commit(dual_mode, staged=dual_policy, ack_s=dual_ack if dual_ack is not None else 0.)
            if prefetch is not None and (exact_wire is None or gradient_clock):
                prefetch.observe(gradient_clock[0] if gradient_clock else None)
            return meta
        except BaseException as exc:
            if borrowed_weights is not None:
                borrowed_weights.release()
            if owner is None:
                self.close()
                raise
            if counts is not None:
                # Only the root reads these inputs. The result can have active remote readers
                # until every seen marker has arrived, even when an earlier operation failed.
                consumed = [(f"{base}/host{rank}", count) for rank, count in zip(self._retire_body_sources, counts)]
                if seen_for_cleanup is not None:
                    consumed.append((result_key, global_chunks))
                with suppress(BaseException):
                    delete_frames(self.store, consumed)
            if seen_for_cleanup is not None:
                for key in seen_for_cleanup:
                    with suppress(BaseException):
                        self.store.delete_key(key)
            with suppress(BaseException):
                self.close()
            if failure is not None and (not isinstance(exc, RuntimeError) or str(exc) != failure):
                raise RuntimeError(failure) from exc
            raise


class _LinuxReadSlot:
    """Read an owner's POSIX shared mapping without registering a second resource tracker."""

    def __init__(self, name):
        import mmap
        import stat

        if (not isinstance(name, str) or not name.startswith("psm_") or not 5 <= len(name) <= 36
                or any(c not in "0123456789abcdef" for c in name[4:])):
            raise OSError("Unrecognized Linux shared-memory name")
        fd = os.open(Path("/dev/shm") / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or not 32 <= info.st_size <= sys.maxsize or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077 or info.st_nlink != 1):
                raise OSError("Unusable Linux shared-memory slot")
            self.size = info.st_size
            try:
                self.buf = mmap.mmap(fd, self.size, access=mmap.ACCESS_READ)
            except (ValueError, OverflowError) as exc:
                raise OSError("Cannot map the Linux shared-memory slot") from exc
        finally:
            os.close(fd)

    def close(self):
        self.buf.close()


def _open(name=None, size=None):
    from multiprocessing.shared_memory import SharedMemory

    if os.name != "nt" and sys.version_info < (3, 13):
        if not sys.platform.startswith("linux"):
            raise OSError("independent shared-memory attachments unavailable")
        if size is None:
            return _LinuxReadSlot(name)
    if size is None:
        kwargs = {} if sys.version_info < (3, 13) else {"track": False}
        return SharedMemory(name=name, **kwargs)
    memory = SharedMemory(create=True, size=max(32, size))
    try:
        if sys.platform.startswith("linux"):
            # tmpfs truncation is lazy. Reserve real pages before touching the mapping.
            flags = os.O_RDWR | os.O_NOFOLLOW
            fd = os.open(Path("/dev/shm") / memory.name, flags)
            try:
                os.posix_fallocate(fd, 0, memory.size)
            finally:
                os.close(fd)
        proof = secrets.token_bytes(32)
        memory.buf[:32] = proof
        return memory, [memory.name, hashlib.sha256(proof).hexdigest()]
    except BaseException:
        memory.close()
        memory.unlink()
        raise


def _attach(descriptor):
    if not isinstance(descriptor, (list, tuple)) or len(descriptor) != 2:
        return None
    name, expected = descriptor
    if not isinstance(name, str) or not name or not isinstance(expected, str) or len(expected) != 64:
        return None
    memory = None
    try:
        memory = _open(name=name)
        proof = bytes(memory.buf[:32])
        if len(proof) == 32 and hashlib.sha256(proof).hexdigest() == expected:
            return memory
    except (OSError, ImportError, AttributeError, NotImplementedError, ValueError, TypeError,
            BufferError, OverflowError, MemoryError):
        pass
    if memory is not None:
        try:
            memory.close()
        except (OSError, BufferError):
            pass
    return None


def _groups(rows, *, group_fallback=False, allow_root_pair=False):
    expected = list(range(len(rows)))
    if group_fallback:
        # Only identical, mutually visible sets qualify. An asymmetric set falls
        # back to individual readers without invalidating an unrelated set.
        reports = {}
        for rank, visible in enumerate(rows):
            if rank in visible:
                reports.setdefault(tuple(visible), []).append(rank)
        rows = [[rank] for rank in expected]
        for visible, members in reports.items():
            if visible == tuple(members):
                for rank in members:
                    rows[rank] = members
    if any(i not in row or row != sorted(set(row)) for i, row in enumerate(rows)):
        return None
    groups = [row for i, row in enumerate(rows) if row[0] == i]
    if sorted(i for row in groups for i in row) != expected:
        return None
    if any(rows[i] != row for row in groups for i in row):
        return None
    # Ordinary grouping saves duplicate remote weights. A root pair is only
    # useful for its separately negotiated BF16-gradient path.
    if any(len(row) > 1 for row in groups[1:]) or allow_root_pair and groups == [[0, 1], [2]]:
        return groups
    return None


class _HostMemory:
    def __init__(self, rank, store):
        self.rank, self.store = rank, store
        self.signals = None
        self.slots = {}
        self.resources = ExitStack()

    def close(self):
        channel, self.signals = self.signals, None
        try:
            if channel is not None:
                channel.close()
        finally:
            try:
                self.resources.close()
            finally:
                self.slots.clear()

    def __del__(self):
        self.close()

    def publish(self, key, header, data):
        slot = self.slots[self.rank]
        if len(data) > slot.size:
            raise ValueError("Payload exceeds the local slot")
        slot.buf[:len(data)] = data
        control = self.store if self.signals is None else self.signals
        control.set(key, json.dumps([header, len(data)], separators=(",", ":"), allow_nan=False))

    def read(self, key, rank, *, can_borrow=None):
        control = self.store if self.signals is None else self.signals
        header, size = json.loads(control.get(key))
        if "error" in header and size == 0:
            return header, b""
        slot = self.slots[rank]
        if type(size) is not int or not 0 <= size <= slot.size:
            raise ValueError("Invalid local slot length")
        if can_borrow is not None and size >= _MIN_WEIGHT_BYTES and can_borrow():
            return header, memoryview(slot.buf)[:size]
        return header, bytes(slot.buf[:size])


def _offer(resources, size):
    try:
        memory, descriptor = _open(size=size)
    except (OSError, ImportError, AttributeError, NotImplementedError, OverflowError, MemoryError):
        return None, None
    resources.callback(memory.unlink)
    resources.callback(memory.close)
    return memory, descriptor


def _discover_host_memory(store, prefix, rank, world_size, weight_bytes, grad_bytes, *, group_fallback=False, pair=False,
                          allow_root_pair=False, verified_root_pair=False):
    """Prove mutual access, map one bounded slot per local sender, agree or fall back."""
    control = f"{prefix}/host-memory-v1"
    keys = []

    def gather(label, item):
        batch = [f"{control}/{label}/{i}" for i in range(world_size)]
        keys.extend(batch)
        store.set(batch[rank], json.dumps(item))
        return [json.loads(entry) for entry in store.multi_get(batch)]

    local = _HostMemory(rank, store)
    keep = False
    try:
        with ExitStack() as probe:
            _, descriptor = _offer(probe, 32)
            offers = gather("offer", descriptor)
            visible = []
            for i, remote in enumerate(offers):
                handle = _attach(remote)
                if handle is not None:
                    visible.append(i)
                    handle.close()
            # A rank with no mappings uses the Store alone. Peers still have to
            # agree on every multi-rank group before sharing a slot.
            rows = gather("visible", visible or [rank])
            if pair:
                groups = [[0, 1]] if rows == [[0, 1], [0, 1]] else None
            elif verified_root_pair:
                # A sanitized visibility report is insufficient for the negotiated root pair.
                groups = [[0, 1], [2]] if rows == [[0, 1], [0, 1], [2]] else None
            else:
                groups = _groups(rows, group_fallback=group_fallback, allow_root_pair=allow_root_pair)
        if groups is not None:
            members = next(row for row in groups if rank in row)
            descriptor = None
            if len(members) > 1:
                size = weight_bytes if rank == members[0] else grad_bytes
                own, descriptor = _offer(local.resources, size)
                if own is not None:
                    local.slots[rank] = own
            slots = gather("slot", descriptor)
            if len(members) > 1:
                # Leaders read their followers. Followers only read their leader.
                readers = members[1:] if rank == members[0] else members[:1]
                for i in readers:
                    handle = _attach(slots[i])
                    if handle is not None:
                        local.slots[i] = handle
                        local.resources.callback(handle.close)
                ready = rank in local.slots and all(i in local.slots for i in readers)
            else:
                ready = True
            readiness = gather("ready", ready)
            keep = all(readiness)
            if group_fallback and not keep and not verified_root_pair:
                # All ranks have finished attempting their mappings. Release the
                # failed group's slots and agree on a plan from the same votes.
                confirmed = [[i] for i in range(world_size)]
                for group in groups:
                    if all(readiness[i] for i in group):
                        for i in group:
                            confirmed[i] = group
                if len(confirmed[rank]) == 1:
                    local.close()
                groups = _groups(confirmed, allow_root_pair=allow_root_pair)
                keep = groups is not None
        seen = [f"{control}/seen/{i}" for i in range(1, world_size)]
        if rank:
            store.set(seen[rank-1], b"1")
        else:
            store.wait(seen)
            for key in keys + seen:
                store.delete_key(key)
        if keep:
            return groups, local
        return None, None
    except BaseException:
        keep = False
        raise
    finally:
        if not keep:
            local.close()
