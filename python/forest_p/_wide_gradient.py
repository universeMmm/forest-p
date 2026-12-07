"""Bounded lossless Store transport for wide grouped FP32 gradients."""

from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import struct
from time import perf_counter

from ._exact_group_gradient import backend as native_backend


CAPABILITY = "wide_group_gradient_v1"
MARKER = "gradient_wide_exponent_zstd_v1"
MODE = "wide-exact-exponent-zstd"
DESCRIPTOR_MARKER = b"E"
BLOCK_BYTES = 4 << 20
_BODY, _TERMINAL, _ABORT_PENDING, _ABORT = b"B", b"T", b"P", b"X"
_MAGIC = b"FEW1"
_FRAME = struct.Struct("<4sII")
_LENGTH = struct.Struct("<I")
_COUNTS = struct.Struct("<QQ")
_ABORT_COUNT = struct.Struct("<Q")
_DIGEST_BYTES = sha256().digest_size
_MAX_ERROR_BYTES = 256


class SetupError(ValueError):
    """Publication failed before attempting to set the descriptor."""


@dataclass(frozen=True, slots=True)
class Publication:
    count: int
    wire_bytes: int
    seal: str | None
    encode_s: float
    publish_s: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Decoded:
    wire_bytes: int
    seal: str
    decode_s: float
    first_decoded_s: float


def supports(raw_bytes):
    return type(raw_bytes) is int and (64 << 20) < raw_bytes <= (128 << 20) and raw_bytes % 4 == 0


def _wire_bound(raw_bytes, chunk_bytes):
    if not supports(raw_bytes) or type(chunk_bytes) is not int or not 0 < chunk_bytes <= BLOCK_BYTES:
        raise ValueError("Invalid wide gradient layout")
    records = (raw_bytes + BLOCK_BYTES - 1) // BLOCK_BYTES
    return _FRAME.size + records * _LENGTH.size + raw_bytes + _DIGEST_BYTES


def _set_retry(store, key, value):
    try:
        store.set(key, value)
    except (OSError, RuntimeError):
        # The write may have succeeded. Only retry the identical value.
        store.set(key, value)


def publish(store, key, header, raw, codec, *, phase, chunk_bytes):
    """Publish the early descriptor, FEW1 records and the counted terminal.

    The caller owns the application barrier. After a recoverable publication
    error the sender still joins it so the reader can retire all indexed keys.
    """
    started = perf_counter()
    try:
        if (type(header) is not dict or "error" in header or MARKER in header
                or type(phase) is not int or phase < 0 or type(raw) is not bytes or codec is None):
            raise ValueError("Invalid early wide gradient envelope")
        _wire_bound(len(raw), chunk_bytes)
        framed = {**header, MARKER: [phase, len(raw), BLOCK_BYTES]}
        metadata = json.dumps(framed, separators=(",", ":"), allow_nan=False).encode()
        if _LENGTH.size + len(metadata) > chunk_bytes:
            raise ValueError("Early wide gradient metadata exceeds one Store chunk")
        descriptor = DESCRIPTOR_MARKER + _LENGTH.pack(len(metadata)) + metadata
        pending = bytearray(chunk_bytes + 1)
        pending[0] = _BODY[0]
    except (MemoryError, OverflowError, RecursionError, TypeError, ValueError, struct.error) as exc:
        raise SetupError(str(exc)) from exc

    # Once the descriptor SET has been attempted, the writer cannot switch to RAW.
    _set_retry(store, key, descriptor)
    digest = sha256()
    pending_view = memoryview(pending)
    filled = index = wire_bytes = 0
    encode_s = 0.
    failed_set = False

    def flush():
        nonlocal filled, index, failed_set
        value = bytes(pending_view[:1 + filled])
        failed_set = True
        store.set(f"{key}/{index}", value)
        failed_set = False
        filled = 0
        index += 1

    def append(piece):
        nonlocal filled, wire_bytes
        wire_bytes += len(piece)
        source = memoryview(piece)
        offset = 0
        while offset < len(source):
            count = min(len(source) - offset, chunk_bytes - filled)
            pending_view[1 + filled:1 + filled + count] = source[offset:offset + count]
            offset += count
            filled += count
            if filled == chunk_bytes:
                flush()

    try:
        append(_FRAME.pack(_MAGIC, len(raw), BLOCK_BYTES))
        for offset in range(0, len(raw), BLOCK_BYTES):
            mark = perf_counter()
            block = raw[offset:offset + BLOCK_BYTES]
            digest.update(block)
            try:
                encoded = codec.pack(block)
            except (MemoryError, OSError, OverflowError, ValueError):
                encoded = None
            encode_s += perf_counter() - mark
            if type(encoded) is bytes and 0 < len(encoded) < len(block):
                append(_LENGTH.pack(len(encoded)))
                append(encoded)
            else:
                append(_LENGTH.pack(0))
                append(block)
        seal = digest.digest()
        append(seal)
        if filled:
            flush()
    except Exception as exc:
        message = f"Wide gradient publication failed: {type(exc).__name__}: {exc}"
        reason = message.encode(errors="replace")[:_MAX_ERROR_BYTES]
        if failed_set:
            # A reader that passed the failed index can read the next index.
            # A reader still at that index sees the redirect before the terminal.
            _set_retry(store, f"{key}/{index}", _ABORT_PENDING)
            index += 1
        count = index + 1
        _set_retry(store, f"{key}/{index}", _ABORT + _ABORT_COUNT.pack(count) + reason)
        return Publication(count, 0, None, encode_s, perf_counter() - started, message)

    terminal = _TERMINAL + _COUNTS.pack(index, wire_bytes)
    _set_retry(store, f"{key}/{index}", terminal)
    return Publication(index + 1, wire_bytes, seal.hex(), encode_s, perf_counter() - started)


class _Body:
    def __init__(self, store, key, chunk_bytes, wire_limit, max_chunks):
        self._store, self._key = store, key
        self._chunk_bytes, self._wire_limit = chunk_bytes, wire_limit
        self._max_chunks = min(max_chunks, (wire_limit + chunk_bytes - 1) // chunk_bytes + 1)
        self._remaining = memoryview(b"")
        self._short_part = self._abort_pending = self._terminated = False
        self.count = self.wire_bytes = 0
        self.fetch_s = 0.

    def _next_piece(self):
        while not self._terminated:
            if self.count == self._max_chunks:
                self._terminated = True
                raise ValueError("Early wide gradient transfer exceeds its part bound")
            started = perf_counter()
            try:
                value = self._store.get(f"{self._key}/{self.count}")
            finally:
                self.fetch_s += perf_counter() - started
            self.count += 1
            if type(value) is not bytes:
                raise ValueError("Invalid early wide gradient Store value")
            tag = value[:1]
            if value == _ABORT_PENDING and not self._abort_pending:
                self._abort_pending = True
                continue
            if tag == _ABORT:
                self._terminated = True
                size = 1 + _ABORT_COUNT.size
                if not size < len(value) <= size + _MAX_ERROR_BYTES:
                    raise ValueError("Invalid early wide gradient error terminal")
                if _ABORT_COUNT.unpack_from(value, 1)[0] != self.count:
                    raise ValueError("Invalid early wide gradient error count")
                raise ValueError(value[size:].decode(errors="replace"))
            if self._abort_pending:
                raise ValueError("Missing early wide gradient error terminal")
            if tag == _TERMINAL:
                self._terminated = True
                if len(value) != 1 + _COUNTS.size:
                    raise ValueError("Invalid early wide gradient terminal size")
                parts, wire_bytes = _COUNTS.unpack_from(value, 1)
                if parts == 0 or parts != self.count - 1 or wire_bytes != self.wire_bytes:
                    raise ValueError("Invalid early wide gradient terminal counts")
                return False
            if tag != _BODY or self._short_part or not 1 < len(value) <= 1 + self._chunk_bytes:
                raise ValueError("Invalid early wide gradient body part")
            size = len(value) - 1
            self._short_part = size != self._chunk_bytes
            self.wire_bytes += size
            if self.wire_bytes > self._wire_limit:
                raise ValueError("Early wide gradient body exceeds its wire bound")
            self._remaining = memoryview(value)[1:]
            return True
        return False

    def take(self, size):
        if not self._remaining and not self._next_piece():
            raise ValueError("Truncated wide gradient frame")
        if size <= len(self._remaining):
            value = bytes(self._remaining[:size])
            self._remaining = self._remaining[size:]
            return value
        parts = []
        while size > len(self._remaining):
            parts.append(self._remaining)
            size -= len(self._remaining)
            if not self._next_piece():
                raise ValueError("Truncated wide gradient frame")
        parts.append(self._remaining[:size])
        self._remaining = self._remaining[size:]
        return b"".join(parts)

    def finish(self):
        if self._remaining or self._next_piece():
            raise ValueError("Unexpected trailing wide gradient bytes")

    def drain(self):
        # Rejected frames still have to reach a terminal before retirement.
        while not self._terminated:
            try:
                self._next_piece()
            except ValueError:
                continue


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate early wide gradient metadata field")
    return result


def _invalid_literal(value):
    raise ValueError(f"Invalid early wide gradient metadata literal {value}")


def _header(descriptor, phase, raw_bytes, chunk_bytes, mask_size, forbidden_markers):
    start = 1 + _LENGTH.size
    if (type(descriptor) is not bytes or descriptor[:1] != DESCRIPTOR_MARKER
            or not start <= len(descriptor) <= 1 + chunk_bytes
            or _LENGTH.unpack_from(descriptor, 1)[0] != len(descriptor) - start):
        raise ValueError("Invalid early wide gradient descriptor")
    header = json.loads(descriptor[start:], object_pairs_hook=_unique_fields, parse_constant=_invalid_literal)
    if type(header) is not dict or "error" in header or any(k in header for k in forbidden_markers):
        raise ValueError("Invalid early wide gradient envelope")
    marker, mask = header.get(MARKER), header.get("mask")
    if (type(phase) is not int or phase < 0 or type(marker) is not list
            or any(type(value) is not int for value in marker) or marker != [phase, raw_bytes, BLOCK_BYTES]):
        raise ValueError("Wide gradient phase or layout disagrees with the grant")
    if type(mask_size) is not int or mask_size <= 0 or type(mask) is not list or len(mask) != mask_size:
        raise ValueError("Invalid wide gradient mask")
    if any(used is not True for used in mask):
        raise ValueError("Wide gradient requires a complete FP32 mask")
    return header


def receive(store, key, descriptor, accumulator, codec, *, phase, raw_bytes, chunk_bytes, max_chunks,
            authorized, mask_size, forbidden_markers=()):
    """Decode to staged FP32 accumulation or a verified bytearray.

    The accumulator must be step-local. A rejected frame never installs its
    staged result. The caller sends the collective error and owns retirement.
    """
    if type(max_chunks) is not int or max_chunks < 2:
        raise ValueError("Invalid wide gradient part bound")
    body = _Body(store, key, chunk_bytes, _wire_bound(raw_bytes, chunk_bytes), max_chunks)
    began = perf_counter()
    decode_s = 0.
    first_decoded_s = raw_seal = None

    def pieces():
        nonlocal first_decoded_s, decode_s, raw_seal
        if _FRAME.unpack(body.take(_FRAME.size)) != (_MAGIC, raw_bytes, BLOCK_BYTES):
            raise ValueError("Wide gradient frame header disagrees with the local layout")
        digest = sha256()
        for offset in range(0, raw_bytes, BLOCK_BYTES):
            started = perf_counter()
            fetch_at_start = body.fetch_s
            size = min(raw_bytes - offset, BLOCK_BYTES)
            encoded, = _LENGTH.unpack(body.take(_LENGTH.size))
            if encoded >= size:
                raise ValueError("Invalid encoded wide gradient block length")
            block = codec.unpack(body.take(encoded), size) if encoded else body.take(size)
            if type(block) is not bytes or len(block) != size:
                raise ValueError("Invalid decoded wide gradient block")
            digest.update(block)
            decoded_at = perf_counter()
            decode_s += decoded_at - started - (body.fetch_s - fetch_at_start)
            if first_decoded_s is None:
                first_decoded_s = decoded_at - began
            view = memoryview(block)
            for start in range(0, size, chunk_bytes):
                yield view[start:start + chunk_bytes]
        seal = digest.digest()
        if seal != body.take(_DIGEST_BYTES):
            raise ValueError("Wide gradient digest mismatch")
        body.finish()
        raw_seal = seal.hex()

    try:
        header = _header(descriptor, phase, raw_bytes, chunk_bytes, mask_size, forbidden_markers)
        if authorized is not True or codec is None:
            raise ValueError("Wide gradient was not authorized")
        if accumulator is None:
            data = bytearray(raw_bytes)
            view = memoryview(data)
            offset = 0
            for piece in pieces():
                end = offset + len(piece)
                view[offset:end] = piece
                offset = end
        else:
            if accumulator.words != raw_bytes // 4 or len(accumulator.sizes) != mask_size:
                raise ValueError("Wide gradient accumulator disagrees with the local layout")
            accumulator.add(pieces(), header["mask"], raw_bytes // 4)
            data = raw_bytes
        if raw_seal is None:
            raise ValueError("Wide gradient was not completely consumed")
        return header, data, body.count, Decoded(body.wire_bytes, raw_seal, decode_s, first_decoded_s)
    except (MemoryError, OSError, OverflowError, RecursionError, RuntimeError, ValueError, struct.error) as exc:
        with suppress(OSError, RuntimeError):
            body.drain()
        error = f"rank 0 could not read early wide gradient: {exc}"
        return {"error": error}, 0 if accumulator is not None else b"", body.count, None
