"""Optional BF16 gradient transport and the ACK-committed raw sampling lease."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import isfinite
import struct
import sys

from . import _uplink_dispatch


CAPABILITY = "grouped_gradient_bf16_v2"
COMPLETE = "grouped_gradient_complete_v1"
MARKER = "grouped_gradient_bf16_phase_v1"
GRANT = "grouped_gradient_grant_v2"
RECEIPT = "grouped_gradient_bf16_receipt_v2"
VERSION = 2
LEASE = 4
STRIDE = 2
BF16 = "bf16"
RAW = "raw-fp32"
_MAGIC = b"FPG1"
_HEADER = struct.Struct("<4sQII32s")


@cache
def array_backend():
    if sys.byteorder != "little":
        return None
    try:
        import numpy
    except (ImportError, OSError):
        return None
    return numpy


def offer(layout, raw_bytes):
    return [VERSION, layout, raw_bytes]


def matches(value, layout, raw_bytes):
    return (type(value) is list and len(value) == 3 and type(value[0]) is int
            and type(value[1]) is str and type(value[2]) is int
            and value == offer(layout, raw_bytes))


def complete_mask(mask, count):
    return type(mask) is list and len(mask) == count > 0 and all(used is True for used in mask)


def matching_trainable(value, expected):
    return (type(value) is list and len(value) == len(expected)
            and all(observed is wanted for observed, wanted in zip(value, expected)))


@dataclass(frozen=True, slots=True)
class Grant:
    phase: int = 0
    remaining: int = 0

    def _check_phase(self, phase):
        if type(phase) is not int or phase != self.phase or not 0 <= phase < sys.maxsize - 1:
            raise ValueError("Out of order grouped gradient grant")

    def allows(self, phase):
        self._check_phase(phase)
        return self.remaining > 0

    def next(self, phase, *, sent_bf16, eligible, confirmed_slow):
        active = self.allows(phase)
        if sent_bf16 and not active:
            raise ValueError("BF16 gradient without a committed grant")
        if eligible and sent_bf16:
            remaining = self.remaining - 1
        elif eligible and not active and confirmed_slow:
            remaining = LEASE
        else:
            remaining = 0
        return Grant(phase + 1, remaining)

    def to_wire(self):
        return [VERSION, self.phase, self.remaining]

    def accept(self, phase, value):
        self._check_phase(phase)
        remaining = self.remaining - 1 if self.remaining else LEASE
        if (type(value) is not list or len(value) != 3 or any(type(part) is not int for part in value)
                or value[0] != VERSION or value[1] != phase + 1 or value[2] not in (0, remaining)):
            raise ValueError("Invalid grouped gradient grant")
        return Grant(value[1], value[2])

    def samples(self, phase):
        return self.allows(phase) and (LEASE - self.remaining) % STRIDE == 0


@dataclass(frozen=True, slots=True)
class Receipt:
    phase: int
    bytes: int
    checksum: str
    encode_s: float
    publication_s: float

    def to_wire(self):
        return [VERSION, self.phase, BF16, self.bytes, self.checksum, self.encode_s, self.publication_s]


def _seconds(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 86_400


def read_receipt(value, phase, previous):
    """Bind the receipt to the exact previous validated BF16 publication."""
    if value is None:
        return None
    if (type(value) is not list or len(value) != 7 or len(previous or ()) != 3
            or type(value[0]) is not int or value[0] != VERSION or type(value[1]) is not int
            or value[1] != phase - 1 or value[2] != BF16 or type(value[3]) is not int
            or (value[1], value[3], value[4]) != previous
            or not _seconds(value[5]) or not _seconds(value[6]) or value[6] <= 0):
        raise ValueError("Invalid acknowledged grouped BF16 receipt")
    return Receipt(value[1], value[3], value[4], value[5], value[6])


@dataclass(frozen=True, slots=True)
class Cost:
    phase: int = -1
    seconds: float = 0.

    def observe(self, receipt):
        if receipt is None:
            return self
        seconds = receipt.encode_s + receipt.publication_s
        if (1 <= receipt.phase-self.phase <= LEASE+1 and .5*self.seconds <= seconds <= 2*self.seconds):
            seconds = .5*(self.seconds + seconds)
        return Cost(receipt.phase, seconds)


@dataclass(frozen=True, slots=True)
class Budget:
    mode: str
    phase: int
    seconds: float
    source: str


def budget(phase, grant, bf16, raw_prior, raw_next, decision, *, compressed, expiring, compute_s, eligible):
    next_phase = phase + 1
    slow_floor = max(.012, .20 * compute_s)
    if grant.remaining:
        if eligible and 2 <= next_phase-bf16.phase <= LEASE+1 and bf16.seconds >= slow_floor:
            return Budget(BF16, bf16.phase, bf16.seconds, "measured_bf16")
        return None
    if decision.delays[1] > 0:
        return Budget(RAW, raw_next.phase, decision.delays[1], "native_raw")
    if not eligible or not raw_prior.slow:
        return None
    if (compressed and expiring and 2 <= next_phase-raw_prior.phase <= LEASE+2
            and not (next_phase-bf16.phase <= 3 and bf16.seconds <= max(.006, .10 * compute_s))):
        return Budget(RAW, raw_prior.phase, raw_prior.elapsed_s, "first_raw_probe")
    if (not compressed and raw_next.phase == phase-1 and 1 <= raw_next.phase-raw_prior.phase <= LEASE+2
            and max(slow_floor, .5*raw_prior.elapsed_s) <= raw_next.elapsed_s <= 2*raw_prior.elapsed_s):
        return Budget(RAW, raw_next.phase, min(raw_next.elapsed_s, raw_prior.elapsed_s), "confirmed_raw_resume")
    return None


def _context(phase, rank, raw_bytes):
    if (type(phase) is not int or not 0 <= phase < sys.maxsize
            or type(rank) is not int or not 0 < rank < (1 << 32)
            or not _uplink_dispatch.supported_compression_size(raw_bytes)):
        raise ValueError("Unsupported BF16 gradient frame context")


def encode(np, phase, rank, raw):
    _context(phase, rank, len(raw))
    # Check input independently. NaN payloads can overflow the integer rounding.
    floats = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(floats).all():
        raise ValueError("Gradient cannot be transported as finite BF16")
    values = floats.view("<u4")
    scratch = np.empty_like(values)
    np.right_shift(values, 16, out=scratch)
    scratch &= 1
    scratch += 0x7fff
    scratch += values
    rounded = np.empty(values.shape, dtype="<u2")
    np.right_shift(scratch, 16, out=rounded, casting="unsafe")
    if ((rounded & 0x7f80) == 0x7f80).any():
        raise ValueError("Gradient cannot be transported as finite BF16")
    body = memoryview(rounded).cast("B")
    return _HEADER.pack(_MAGIC, phase, rank, len(rounded), sha256(body).digest()) + body


def body_seal(packet):
    return _HEADER.unpack_from(packet)[-1].hex()


def decode(np, phase, rank, raw_bytes, packet):
    _context(phase, rank, raw_bytes)
    if len(packet) != _HEADER.size + raw_bytes // 2:
        raise ValueError("Unexpected grouped BF16 gradient length")
    magic, generation, sender, count, checksum = _HEADER.unpack_from(packet)
    body = memoryview(packet)[_HEADER.size:]
    if (magic != _MAGIC or generation != phase or sender != rank or count != raw_bytes // 4
            or sha256(body).digest() != checksum):
        raise ValueError("Grouped BF16 gradient phase, sender, length or checksum mismatch")
    values = np.frombuffer(body, dtype="<u2")
    if ((values & 0x7f80) == 0x7f80).any():
        raise ValueError("Nonfinite grouped BF16 gradient")
    return np.left_shift(values, 16, dtype="<u4").tobytes(), checksum.hex()
