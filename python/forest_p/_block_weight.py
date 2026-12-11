"""Optional, bounded, exact weight deltas over adjacent little-endian FP32 frames."""

from functools import cache
from hashlib import sha256
import struct
import sys

from ._exact_portable_codec import _NativeZstd, _OptionalZstd, _StdlibZstd, _ZSTD_MAGIC, _zstd_window_size


MODE = "word-delta-zstd-block-v1"
BLOCK_BYTES = 4 << 20
MAX_WEIGHT_BYTES = 128 << 20
_LENGTH = struct.Struct("<I")
_MAX_WINDOW = 3 * BLOCK_BYTES // 4


def _block_count(raw_bytes):
    if type(raw_bytes) is not int or not 0 < raw_bytes <= MAX_WEIGHT_BYTES or raw_bytes % 4:
        raise ValueError("Invalid FP32 weight length")
    return (raw_bytes + BLOCK_BYTES - 1) // BLOCK_BYTES


def max_wire_bytes(raw_bytes):
    return raw_bytes + _LENGTH.size * _block_count(raw_bytes)


def _check_zstd_frame(packet, start):
    if len(packet) - start < 6 or packet[start:start + 4] != _ZSTD_MAGIC:
        raise ValueError("Expected one Zstd weight block")
    flags = packet[start + 4]
    if flags & 0x1B:
        raise ValueError("Zstd weight blocks cannot use a dictionary or reserved frame flags")
    # Single-segment frames use the validated content size as their window.
    if not flags & 0x20 and _zstd_window_size(packet[start + 5]) > _MAX_WINDOW:
        raise ValueError("Zstd weight block window exceeds the allowed size")


class _Encoder:
    def __init__(self, codec, before, current):
        if type(before) is not bytes or type(current) is not bytes or len(before) != len(current):
            raise ValueError("Expected equally sized immutable weight frames")
        _block_count(len(current))
        self._codec = codec
        self._before = memoryview(before)
        self._current = memoryview(current)
        capacity = min(BLOCK_BYTES, len(current))
        self._planes = memoryview(bytearray(capacity))
        self._packet = memoryview(bytearray(capacity + _LENGTH.size))

    def encode_block(self, offset):
        if type(offset) is not int or not 0 <= offset < len(self._current) or offset % BLOCK_BYTES:
            raise ValueError("Weight block offset is out of range or misaligned")
        end = min(len(self._current), offset + BLOCK_BYTES)
        span = end - offset
        words = span // 4
        planes, packet = self._planes, self._packet
        self._codec._planes.word_delta_split_into(self._before[offset:end], self._current[offset:end], planes[:span])
        start = _LENGTH.size + words
        compressed = self._codec._zstd.compress_into(planes[words:span], packet[start:_LENGTH.size + span])
        if compressed is None or words + compressed >= span:
            body_length = span
            packet[_LENGTH.size:_LENGTH.size + span] = self._current[offset:end]
        else:
            body_length = words + compressed
            packet[_LENGTH.size:start] = planes[:words]
        _LENGTH.pack_into(packet, 0, body_length)
        return bytes(packet[:_LENGTH.size + body_length])


class _OwnedWeights(bytearray):
    """A verified receiver buffer, held privately until the next application ACK."""

    __slots__ = ()


class _Decoder:
    def __init__(self, codec, before, encoded_bytes, expected_hex, *, owned=False):
        if type(before) not in (bytes, _OwnedWeights):
            raise ValueError("Unexpected weight predecessor buffer")
        size = len(before)
        blocks = _block_count(size)
        if type(encoded_bytes) is not int or not (1 + _LENGTH.size) * blocks <= encoded_bytes <= max_wire_bytes(size):
            raise ValueError("Invalid encoded weight length")
        if type(expected_hex) is not str or len(expected_hex) != 2 * sha256().digest_size:
            raise ValueError("Invalid weight SHA-256")
        self._digest = bytes.fromhex(expected_hex)
        if len(self._digest) != sha256().digest_size:
            raise ValueError("Invalid weight SHA-256")
        self._reconstructed_digest = sha256()
        self._codec = codec
        self._before = memoryview(before).toreadonly()
        self._owned = owned
        self._output = memoryview(_OwnedWeights(size) if owned else bytearray(size))
        capacity = min(BLOCK_BYTES, size)
        self._packet = memoryview(bytearray(capacity + _LENGTH.size))
        self._planes = memoryview(bytearray(capacity))
        self._wire_left = encoded_bytes
        self._offset = self._filled = 0
        self._target = _LENGTH.size

    def _apply(self, span):
        end = self._offset + span
        out = self._output[self._offset:end]
        if self._target == _LENGTH.size + span:
            out[:] = self._packet[_LENGTH.size:self._target]
            return
        words = span // 4
        start = _LENGTH.size + words
        packet = bytes(self._packet[:self._target])
        _check_zstd_frame(packet, start)
        self._planes[:words] = self._packet[_LENGTH.size:start]
        self._codec._zstd.decompress_into(packet, start, self._planes[words:span])
        self._codec._planes.word_delta_merge_into(self._before[self._offset:end], self._planes[:span], out)

    def feed(self, data):
        if self._output is None:
            raise ValueError("Weight decoder already finished")
        with memoryview(data).cast("B") as source:
            if len(source) > self._wire_left:
                raise ValueError("Blockwise weight exceeds its declared encoded length")
            self._wire_left -= len(source)
            position = 0
            while position < len(source):
                span = min(BLOCK_BYTES, len(self._output) - self._offset)
                if not span:
                    raise ValueError("Unexpected trailing weight data")
                amount = min(self._target - self._filled, len(source) - position)
                self._packet[self._filled:self._filled + amount] = source[position:position + amount]
                self._filled += amount
                position += amount
                if self._filled != self._target:
                    continue
                if self._target == _LENGTH.size:
                    body_length, = _LENGTH.unpack_from(self._packet)
                    if body_length != span and not span // 4 + 6 <= body_length < span:
                        raise ValueError("Invalid blockwise weight body length")
                    if body_length > len(source) - position + self._wire_left:
                        raise ValueError("Blockwise weight body exceeds its declared encoded length")
                    self._target += body_length
                    continue
                self._apply(span)
                self._reconstructed_digest.update(self._output[self._offset:self._offset + span])
                self._offset += span
                self._filled = 0
                self._target = _LENGTH.size

    def finish(self):
        if self._output is None:
            raise ValueError("Weight decoder already finished")
        if self._wire_left or self._filled or self._offset != len(self._output):
            raise ValueError("Truncated blockwise weight frame")
        if self._reconstructed_digest.digest() != self._digest:
            raise ValueError("Reconstructed weight digest mismatch")
        if not self._owned:
            return bytes(self._output)
        result = self._output.obj
        self._output.release()
        self._output = None
        return result


class _Codec:
    def __init__(self, planes, zstd):
        self._planes = planes
        self._zstd = zstd

    def encoder(self, before, current):
        return _Encoder(self, before, current)

    def encode_block(self, before, current, offset):
        return self.encoder(before, current).encode_block(offset)

    def decoder(self, before, encoded_bytes, expected_hex, *, owned=False):
        return _Decoder(self, before, encoded_bytes, expected_hex, owned=owned)


@cache
def discover():
    if sys.byteorder != "little":
        return None
    try:
        from . import _exact_gradient_planes as planes
        if not callable(planes.word_delta_split_into) or not callable(planes.word_delta_merge_into):
            return None
    except (AttributeError, ImportError, OSError):
        return None
    before = b"\x00\x00\x80\x3f" * 256
    current = b"\x01\x00\x80\x3f" * 256
    for factory in (_NativeZstd, _StdlibZstd, _OptionalZstd):
        try:
            provider = factory.discover()
            if provider is None:
                continue
            codec = _Codec(planes, provider)
            encoded = codec.encode_block(before, current, 0)
            if len(encoded) >= len(current):
                continue
            decoder = codec.decoder(before, len(encoded), sha256(current).hexdigest())
            decoder.feed(encoded)
            if decoder.finish() == current:
                return codec
        except (AttributeError, ImportError, OSError, TypeError, ValueError):
            continue
    return None
