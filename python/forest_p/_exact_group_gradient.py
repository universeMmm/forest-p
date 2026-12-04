"""Negotiate and validate optional lossless transport for grouped FP32 gradients."""

from time import perf_counter

from ._exact_grant import LEASE, RECEIVER, SENDER
from ._exact_portable_codec import backend


CAPABILITY = "exact_group_gradient_v1"
MARKER = "gradient_exponent_zstd_v1"
GRANT = "exact_gradient_grant"
RECEIPT = "exact_gradient_publish_v1"
MODE = "exact-exponent-zstd"


def encode(codec, data):
    started = perf_counter()
    try:
        packet = codec.pack(data, "exponent-zstd")
    except (MemoryError, OSError, OverflowError, ValueError):
        return None, 0.
    return packet, perf_counter() - started


def validate_marker(marker, phase, size):
    if (type(marker) is not list or len(marker) != 3 or type(marker[0]) is not int or marker[0] != phase
            or type(marker[1]) is not int or marker[1] != size
            or type(marker[2]) not in (float, int) or not 0 <= marker[2] <= 60):
        raise ValueError("Invalid negotiated exact-gradient header")


def permission(value):
    if (type(value) is not list or len(value) != 2 or type(value[0]) is not int
            or not 0 <= value[0] <= LEASE or (value[0] > 0 and value[1] not in (RECEIVER, SENDER))
            or (value[0] == 0 and value[1] is not None)):
        raise ValueError("Invalid exact-gradient permission")
    return value[0]


def publication(value, phase, previous):
    if (previous is None or type(value) is not list or len(value) != 3
            or type(value[0]) is not int or value[0] != phase - 1 or value[0] != previous[0]
            or type(value[1]) is not int or value[1] != previous[1]
            or type(value[2]) not in (float, int) or not 0 < value[2] <= 86_400):
        return None
    return (*value, previous[2])
