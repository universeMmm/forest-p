"""Bounded lossless Store transport for wide grouped FP32 gradients."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import struct
from time import perf_counter

from ._stream_gradient import Accumulator
from ._exact_group_gradient import backend as native_backend
from ._exact_portable_codec import PortableExponentZstd


CAPABILITY = "wide_group_gradient_v1"
MARKER = "gradient_wide_exponent_zstd_v1"
MODE = "wide-exact-exponent-zstd"
CAPABILITY_V2 = "wide_group_gradient_v2"
MARKER_V2 = "gradient_wide_exponent_zstd_v2"
MODE_V2 = "wide-exact-exponent-zstd-v2"
DESCRIPTOR_MARKER = b"E"
BLOCK_BYTES = 4 << 20
_BODY, _TERMINAL, _ABORT_PENDING, _ABORT = b"B", b"T", b"P", b"X"
_MAGIC = b"FEW1"
_MAGIC_V2 = b"FEW2"
_FORMATS = {1: (MARKER, _MAGIC, MODE), 2: (MARKER_V2, _MAGIC_V2, MODE_V2)}
_FRAME = struct.Struct("<4sII")
_LENGTH = struct.Struct("<I")
_COUNTS = struct.Struct("<QQ")
_ABORT_COUNT = struct.Struct("<Q")
_DIGEST_BYTES = sha256().digest_size
_MAX_ERROR_BYTES = 256


class SetupError(ValueError):
    """Publication failed before attempting to set the descriptor."""


class DigestLookahead:
    """Reuse a hash worker and a second block for sequential FEW2 reads."""

    def __init__(self):
        self._executor = self._buffer = None
        self._closed = False

    def buffer(self):
        if self._closed:
            return None
        if self._buffer is None:
            try:
                self._buffer = memoryview(bytearray(BLOCK_BYTES))
            except MemoryError:
                return None
        return self._buffer

    def submit(self, update, block):
        if self._closed:
            return None
        try:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forest-p-few2-digest")
            return self._executor.submit(update, block)
        except (MemoryError, OSError, RuntimeError):
            # Startup may fail after queueing the work but before starting its thread.
            self.close()
            return None

    def close(self):
        self._closed = True
        if self._executor is not None:
            executor, self._executor = self._executor, None
            executor.shutdown(wait=True, cancel_futures=True)
        self._buffer = None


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


def supports_v2(codec):
    return type(codec) is PortableExponentZstd and codec.provider == "libzstd"


def _wire_format(version):
    if type(version) is not int or version not in _FORMATS:
        raise ValueError("Unsupported wide gradient wire version")
    return _FORMATS[version]


def mode_for_version(version):
    return _wire_format(version)[2]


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


def publish(store, key, header, raw, codec, *, phase, chunk_bytes, version=1):
    """Publish the versioned early descriptor, records and counted terminal.

    The caller owns the application barrier. After a recoverable publication
    error the sender still joins it so the reader can retire all indexed keys.
    """
    started = perf_counter()
    try:
        marker, magic, _ = _wire_format(version)
        native = supports_v2(codec)
        if (type(header) is not dict or "error" in header or MARKER in header or MARKER_V2 in header
                or type(phase) is not int or phase < 0 or type(raw) is not bytes or codec is None):
            raise ValueError("Invalid early wide gradient envelope")
        if version == 2 and not native:
            raise ValueError("FEW2 requires native libzstd")
        _wire_bound(len(raw), chunk_bytes)
        framed = {**header, marker: [phase, len(raw), BLOCK_BYTES]}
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
        if native:
            # The Store writer consumes each view before advancing to the next block.
            pack = codec.pack_wide_block_v2 if version == 2 else codec.pack_wide_block
            blocks, packet_type = memoryview(raw), memoryview
        else:
            pack, blocks, packet_type = codec.pack, raw, bytes
        append(_FRAME.pack(magic, len(raw), BLOCK_BYTES))
        for offset in range(0, len(raw), BLOCK_BYTES):
            mark = perf_counter()
            block = blocks[offset:offset + BLOCK_BYTES]
            digest.update(block)
            try:
                encoded = pack(block)
            except (MemoryError, OSError, OverflowError, ValueError):
                encoded = None
            encode_s += perf_counter() - mark
            if type(encoded) is packet_type and 0 < len(encoded) < len(block):
                append(_LENGTH.pack(len(encoded)))
                append(encoded)
            else:
                append(_LENGTH.pack(0))
                append(block)
            del encoded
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


def _header(descriptor, phase, raw_bytes, chunk_bytes, mask_size, forbidden_markers, marker_key=MARKER):
    start = 1 + _LENGTH.size
    if (type(descriptor) is not bytes or descriptor[:1] != DESCRIPTOR_MARKER
            or not start <= len(descriptor) <= 1 + chunk_bytes
            or _LENGTH.unpack_from(descriptor, 1)[0] != len(descriptor) - start):
        raise ValueError("Invalid early wide gradient descriptor")
    header = json.loads(descriptor[start:], object_pairs_hook=_unique_fields, parse_constant=_invalid_literal)
    if type(header) is not dict or "error" in header or any(k in header for k in forbidden_markers):
        raise ValueError("Invalid early wide gradient envelope")
    marker, mask = header.get(marker_key), header.get("mask")
    other_marker = MARKER_V2 if marker_key == MARKER else MARKER
    if (other_marker in header or type(phase) is not int or phase < 0 or type(marker) is not list
            or any(type(value) is not int for value in marker) or marker != [phase, raw_bytes, BLOCK_BYTES]):
        raise ValueError("Wide gradient phase or layout disagrees with the grant")
    if type(mask_size) is not int or mask_size <= 0 or type(mask) is not list or len(mask) != mask_size:
        raise ValueError("Invalid wide gradient mask")
    if any(used is not True for used in mask):
        raise ValueError("Wide gradient requires a complete FP32 mask")
    return header


def receive(store, key, descriptor, accumulator, codec, *, phase, raw_bytes, chunk_bytes, max_chunks,
            authorized, mask_size, forbidden_markers=(), version=1, lookahead=None, block_sink=None):
    """Decode to staged FP32 accumulation or a verified bytearray.

    The accumulator must be step-local. A rejected frame never installs its
    staged result. A native FEW2 block sink stages the decoded bytes for the
    caller to add. The caller sends the collective error and owns retirement.
    """
    if type(max_chunks) is not int or max_chunks < 2:
        raise ValueError("Invalid wide gradient part bound")
    body = _Body(store, key, chunk_bytes, _wire_bound(raw_bytes, chunk_bytes), max_chunks)
    began = perf_counter()
    decode_s = 0.
    first_decoded_s = raw_seal = None
    digest_work = None

    def await_digest():
        nonlocal digest_work
        if digest_work is not None:
            digest_work.result()
            digest_work = None

    def blocks(destination=None, *, materialized=False, alternate=None):
        nonlocal first_decoded_s, decode_s, raw_seal, digest_work
        exponent = None
        if _FRAME.unpack(body.take(_FRAME.size)) != (magic, raw_bytes, BLOCK_BYTES):
            raise ValueError("Wide gradient frame header disagrees with the local layout")
        digest = sha256()
        for offset in range(0, raw_bytes, BLOCK_BYTES):
            started = perf_counter()
            fetch_at_start = body.fetch_s
            size = min(raw_bytes - offset, BLOCK_BYTES)
            encoded, = _LENGTH.unpack(body.take(_LENGTH.size))
            if encoded >= size:
                raise ValueError("Invalid encoded wide gradient block length")
            if destination is None:
                block = codec.unpack(body.take(encoded), size) if encoded else body.take(size)
                if type(block) is not bytes or len(block) != size:
                    raise ValueError("Invalid decoded wide gradient block")
            else:
                if materialized:
                    block = destination[offset:offset + size]
                else:
                    slot = alternate if alternate is not None and offset // BLOCK_BYTES % 2 else destination
                    block = slot[:size]
                if encoded:
                    if exponent is None:
                        exponent = memoryview(bytearray(BLOCK_BYTES // 4))
                    unpack_into(body.take(encoded), block, exponent[:size // 4])
                else:
                    block[:] = body.take(size)
            if alternate is not None:
                # The pending job reads the other slot. Check its result before scheduling this slot,
                # which also makes the other slot available for the next decode.
                await_digest()
                digest_work = lookahead.submit(digest.update, block)
            if digest_work is None:
                digest.update(block)
            decoded_at = perf_counter()
            decode_s += decoded_at - started - (body.fetch_s - fetch_at_start)
            if first_decoded_s is None:
                first_decoded_s = decoded_at - began
            yield block
        if digest_work is not None:
            mark = perf_counter()
            await_digest()
            decode_s += perf_counter() - mark
        seal = digest.digest()
        if seal != body.take(_DIGEST_BYTES):
            raise ValueError("Wide gradient digest mismatch")
        body.finish()
        raw_seal = seal.hex()

    def pieces(blocks):
        for block in blocks:
            view = memoryview(block)
            for start in range(0, len(block), chunk_bytes):
                yield view[start:start + chunk_bytes]

    try:
        marker, magic, _ = _wire_format(version)
        header = _header(descriptor, phase, raw_bytes, chunk_bytes, mask_size, forbidden_markers, marker)
        if authorized is not True or codec is None:
            raise ValueError("Wide gradient was not authorized")
        native = supports_v2(codec)
        if version == 2 and not native:
            raise ValueError("FEW2 requires native libzstd")
        if native:
            unpack_into = codec.unpack_wide_v2_into if version == 2 else codec.unpack_wide_into
        if accumulator is None:
            data = bytearray(raw_bytes)
            view = memoryview(data)
            if native:
                for _ in blocks(view, materialized=True):
                    pass
            else:
                offset = 0
                for block in blocks():
                    end = offset + len(block)
                    view[offset:end] = block
                    offset = end
        else:
            if accumulator.words != raw_bytes // 4 or len(accumulator.sizes) != mask_size:
                raise ValueError("Wide gradient accumulator disagrees with the local layout")
            owned = type(accumulator) is Accumulator
            direct = native and owned and accumulator.chunk_size * 4 >= BLOCK_BYTES
            if block_sink is not None:
                if not direct or version != 2 or lookahead is None:
                    raise ValueError("A staged block sink requires native FEW2 and direct FP32 layout")
                for index, block in enumerate(blocks(block_sink.buffer, alternate=lookahead.buffer())):
                    block_sink.push(index * BLOCK_BYTES, block)
            elif direct:
                alternate = lookahead.buffer() if version == 2 and lookahead is not None else None
                for index, block in enumerate(blocks(accumulator.wide_block_buffer(), alternate=alternate)):
                    buffer = alternate if index % 2 else None
                    accumulator.add_wide_block(index * BLOCK_BYTES // 4, len(block) // 4, buffer=buffer)
            elif native and (owned or version == 2):
                scratch = memoryview(bytearray(BLOCK_BYTES))
                accumulator.add(pieces(blocks(scratch)), header["mask"], raw_bytes // 4)
            else:
                accumulator.add(pieces(blocks()), header["mask"], raw_bytes // 4)
            data = raw_bytes
        if raw_seal is None:
            raise ValueError("Wide gradient was not completely consumed")
        return header, data, body.count, Decoded(body.wire_bytes, raw_seal, decode_s, first_decoded_s)
    except (MemoryError, OSError, OverflowError, RecursionError, RuntimeError, ValueError, struct.error) as exc:
        with suppress(OSError, RuntimeError):
            body.drain()
        error = f"rank 0 could not read early wide gradient: {exc}"
        return {"error": error}, 0 if accumulator is not None else b"", body.count, None
    finally:
        if digest_work is not None:
            digest_work.cancel()
            with suppress(Exception):
                digest_work.result()
