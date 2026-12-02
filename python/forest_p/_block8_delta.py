"""Encode finite FP32 parameters relative to an acknowledged reconstruction."""
from hashlib import sha256
import struct

import numpy as np


BLOCK = 256
HEADER = struct.Struct("<4sBII32s32s32s")
MAGIC = b"FPQ2"
MODES = {"raw": 0, "block8": 2}
F32 = np.dtype("<f4")


def digest(data):
    return sha256(data).digest()


def state_array(data):
    """Accept one contiguous little-endian FP32 vector, serialized to bytes or supplied as an array."""
    if isinstance(data, np.ndarray):
        if data.ndim != 1 or data.dtype != F32 or not data.flags.c_contiguous:
            raise ValueError("Expected a contiguous one-dimensional little-endian FP32 array")
        values = data
    else:
        buf = memoryview(data)
        if buf.ndim != 1 or buf.itemsize != 1 or not buf.c_contiguous or buf.nbytes % 4:
            raise ValueError("Expected serialized one-dimensional FP32 parameters")
        values = np.frombuffer(buf, dtype=F32)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite FP32 parameters")
    return values


def payload_size(mode, n):
    if mode == 0:
        return 4*n
    if mode == 2:
        return 4*((n+BLOCK-1)//BLOCK)+n
    raise ValueError("Unsupported weight frame mode")


def _quantize(diff):
    pad = (-len(diff)) % BLOCK
    blocks = (np.pad(diff, (0, pad)) if pad else diff).reshape(-1, BLOCK)
    peaks = np.abs(blocks).max(axis=1)
    units = np.zeros_like(blocks)
    np.divide(blocks, peaks[:, None], out=units, where=peaks[:, None] > 0)
    codes = np.rint(units * np.float32(127)).astype(np.int8)
    return peaks.tobytes() + codes.ravel()[:len(diff)].tobytes()


def _reconstruct(before, mode, payload):
    n = len(before)
    if mode == 0:
        return np.frombuffer(payload, dtype=F32)
    groups = (n+BLOCK-1)//BLOCK
    peaks = np.frombuffer(payload, dtype=F32, count=groups)
    codes = np.frombuffer(payload, dtype=np.int8, offset=4*groups)
    if (peaks < 0).any() or not np.isfinite(peaks).all() or (codes == -128).any():
        raise ValueError("Invalid block coefficients")
    pad = (-n) % BLOCK
    blocks = (np.pad(codes, (0, pad)) if pad else codes).reshape(-1, BLOCK).astype(F32)
    delta = ((blocks / np.float32(127)) * peaks[:, None]).ravel()[:n]
    with np.errstate(over="ignore", invalid="ignore"):
        return before + delta


def encode(mode, previous, tentative, residual):
    """Carry finite rounding debt across steps. Raw updates flush it into the shared state."""
    if mode not in MODES:
        raise ValueError("Unknown representation")
    before, target = state_array(previous), state_array(tentative)
    if (not isinstance(residual, np.ndarray) or residual.shape != target.shape or residual.dtype != F32
            or before.shape != target.shape or not np.isfinite(residual).all()):
        raise ValueError("Expected equal-size one-dimensional FP32 state and finite residual")
    desired = target.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        np.add(target, residual, out=desired, where=residual != 0)
    if not np.isfinite(desired).all():
        raise ValueError("Feedback-adjusted target is not representable in FP32")

    kind = MODES[mode]
    payload = None
    if kind:
        with np.errstate(over="ignore"):
            diff = desired - before
        if np.isfinite(diff).all():
            payload = _quantize(diff)
        if payload is not None:
            rebuilt = _reconstruct(before, kind, payload)
            with np.errstate(over="ignore", invalid="ignore"):
                error = desired - rebuilt
            if not np.isfinite(rebuilt).all() or not np.isfinite(error).all():
                payload = None
    if payload is None:
        kind = MODES["raw"]
        rebuilt = desired
        payload = desired.tobytes()
        error = np.zeros_like(desired)
    decoded = payload if kind == MODES["raw"] else rebuilt.tobytes()
    header = HEADER.pack(MAGIC, kind, len(before), len(payload), digest(before), digest(payload), digest(decoded))
    return header + payload, decoded, error


def decode(previous, packet):
    before = state_array(previous)
    if len(packet) < HEADER.size:
        raise ValueError("Truncated header")
    tag, kind, n, size, prior, checksum, result_hash = HEADER.unpack_from(packet)
    if (tag != MAGIC or n != len(before) or size != payload_size(kind, n)
            or len(packet) != HEADER.size+size or digest(before) != prior):
        raise ValueError("Invalid frame, length or predecessor")
    payload = memoryview(packet)[HEADER.size:]
    if digest(payload) != checksum:
        raise ValueError("Payload checksum mismatch")
    value = _reconstruct(before, kind, payload)
    if not np.isfinite(value).all() or digest(value) != result_hash:
        raise ValueError("Invalid reconstructed weight state")
    return value.tobytes()
