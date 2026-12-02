"""Exact cold-weight codec. The predictor is a fixed codebook, not an optimizer."""
import hashlib
import zlib

import numpy as np


MODE = "cold-fixed-three-ulp-zrle-v1"
MAX_SIZE = 64 * 1024 * 1024
BLOCK = 65536
WORD = np.dtype("<u4")


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def _rounded(x, shift):
    """Unsigned integer right shift, round to nearest/even (shift >= 1)."""
    whole = x >> shift
    half = (1 << (shift - 1))
    tail = x & ((1 << shift) - 1)
    return whole + ((tail > half) | ((tail == half) & ((whole & 1) != 0)))


def _float_word(value, unit):
    """Represent value * 2**(unit-150) in binary32 with round-to-even."""
    # The aligned integers have magnitude below 2**51 and convert exactly.
    binary64 = np.asarray(value, dtype=np.float64).view(np.int64)
    fraction = binary64 & ((1 << 52) - 1)
    fraction += (1 << 28) - 1
    fraction += (binary64 >> 29) & 1
    fraction >>= 29

    exponent = (binary64 >> 52) & 0x7ff
    exponent += unit
    exponent -= 1046  # Adjust the bias and apply the power-of-two scale.
    exponent <<= 23
    # Adding a rounded fraction of 2**23 carries straight into the exponent.
    exponent += fraction
    binary64 >>= 32
    binary64 &= 1 << 31
    exponent |= binary64
    np.copyto(exponent, 0, where=value == 0)
    return exponent.astype(WORD)


def predictions(words):
    """Compute the two rounded predictions using only 64-bit integer operations."""
    exp = ((words >> 23) & 255).astype(np.int64)
    valid = (exp >= 100) & (exp <= 142)
    # This bound ensures the aligned integer sum fits int64 for every input.
    exp = np.where(valid, exp, 127)
    mant = ((words & 0x7fffff) | 0x800000).astype(np.int64)
    product = mant * 16777166  # 0x3f7fffce, binary32(1 − 0.0003 * 0.01)
    shift = np.where(product >= 1 << 47, 24, 23)
    decayed = _rounded(product, shift)
    carry = decayed == 1 << 24
    decayed = np.where(carry, decayed >> 1, decayed)
    exp = exp - 24 + shift + carry
    unit = np.minimum(exp, 115)
    signed = np.where(words >> 31, -decayed, decayed) << (exp - unit)
    change = 10307922 << (115 - unit)  # 0x399d4952, binary32(0.0003)
    return tuple(np.where(valid, _float_word(v, unit), words) for v in
                 (signed - change, signed + change))


def _difference(target, prediction):
    return (target - prediction).view("<i4").astype(np.int64)


def _size_ok(n):
    return type(n) is int and 0 < n <= MAX_SIZE and n % 4 == 0


def _base(base, size, sha):
    if type(base) is not bytes or len(base) != size or digest(base) != sha:
        raise ValueError("Unexpected constructor bytes")


def encode(base: bytes, target: bytes, base_sha256: str):
    size = len(target)
    if not _size_ok(size) or type(target) is not bytes:
        raise ValueError("Unsupported FP32 byte length")
    _base(base, size, base_sha256)
    before, after = (np.frombuffer(b, WORD) for b in (base, target))
    flags = np.zeros((len(before) + 3) // 4, dtype=np.uint8)
    planes = np.empty((4, len(before)), dtype=np.uint8)
    for i in range(0, len(before), BLOCK):
        old, current = before[i:i+BLOCK], after[i:i+BLOCK]
        best = _difference(current, old)
        selectors = np.zeros(len(old), dtype=np.uint8)
        for index, predicted in enumerate(predictions(old), 1):
            diff = _difference(current, predicted)
            use = np.abs(diff) < np.abs(best)
            best = np.where(use, diff, best)
            selectors[use] = index
        encoded = ((best << 1) ^ (best >> 31)).astype(WORD)
        planes[:, i:i+len(old)] = encoded.view(np.uint8).reshape(-1, 4).T
        for j in range(4):
            col = selectors[j::4]
            flags[i//4:i//4+len(col)] |= col << (2*j)
    z = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS, zlib.DEF_MEM_LEVEL, zlib.Z_RLE)
    payload = b"".join((z.compress(flags), z.compress(planes), z.flush()))
    frame = dict(mode=MODE, phase="0", base_phase="-1", keep=True, size=size,
                 base=base_sha256, sha256=digest(target))
    return frame, payload


def decode(base: bytes, frame: dict, payload: bytes, *, expected_size: int, base_sha256: str):
    if (not _size_ok(expected_size) or type(frame) is not dict
            or frame.get("mode") != MODE or frame.get("phase") != "0"
            or frame.get("base_phase") != "-1" or frame.get("keep") is not True
            or type(frame.get("size")) is not int or frame["size"] != expected_size
            or frame.get("base") != base_sha256 or type(frame.get("sha256")) is not str
            or len(frame["sha256"]) != 64 or type(payload) is not bytes):
        raise ValueError("Invalid cold frame")
    _base(base, expected_size, base_sha256)
    n = expected_size // 4
    flag_bytes = (n + 3) // 4
    decoded_size = expected_size + flag_bytes
    if len(payload) > decoded_size + (decoded_size >> 10) + 64:
        raise ValueError("Overlarge cold packet")
    z = zlib.decompressobj()
    raw = z.decompress(payload, decoded_size + 1)
    if len(raw) != decoded_size or not z.eof or z.unused_data or z.unconsumed_tail:
        raise ValueError("Invalid cold compressed body")
    flags = np.frombuffer(raw, np.uint8, count=flag_bytes)
    if n % 4 and int(flags[-1]) >> (2 * (n % 4)):
        raise ValueError("Invalid selector padding")
    planes = np.frombuffer(raw, np.uint8, offset=flag_bytes).reshape(4, n)
    before = np.frombuffer(base, WORD)
    out = np.empty(n, dtype=WORD)
    for i in range(0, n, BLOCK):
        old = before[i:i+BLOCK]
        selectors = np.empty(len(old), dtype=np.uint8)
        for j in range(4):
            col = selectors[j::4]
            col[:] = (flags[i//4:i//4+len(col)] >> (2*j)) & 3
        if np.any(selectors == 3):
            raise ValueError("Unknown predictor")
        lower, upper = predictions(old)
        pred = np.where(selectors == 0, old, np.where(selectors == 1, lower, upper))
        words = np.ascontiguousarray(planes[:, i:i+len(old)].T).view(WORD).reshape(-1)
        correction = (words >> 1) ^ (np.uint32(0) - (words & 1))
        out[i:i+len(old)] = pred + correction
    result = out.tobytes()
    if digest(result) != frame["sha256"]:
        raise ValueError("Restored weight digest mismatch")
    return result
