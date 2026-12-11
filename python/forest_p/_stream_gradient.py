"""Bounded FP32 accumulation for large, already-published group gradients."""

from itertools import chain
import struct


class Accumulator:
    def __init__(self, torch, sizes, local, chunk_size):
        self.sizes = tuple(sizes)
        self.value = torch.zeros_like(local)
        self.value.add_(local, alpha=1.)
        self.words = local.numel()
        # Amortize PyTorch dispatch across the usual four-chunk Store window.
        self._staging = bytearray(chunk_size * 4 + 4)
        self._buffer = memoryview(self._staging)
        self._numeric = torch.frombuffer(self._staging, dtype=torch.float32)
        self._frombuffer = torch.frombuffer
        self.chunk_size = chunk_size

    def wide_block_buffer(self):
        return self._buffer

    def add_wide_block(self, start, count, *, buffer=None):
        numeric = self._numeric if buffer is None else self._frombuffer(buffer, dtype=self._numeric.dtype)
        self.value[start:start + count].add_(numeric[:count], alpha=1.)

    def add(self, pieces, mask, expected_words):
        if all(mask):
            spans = iter(((0, self.words),))
        else:
            spans = self._active_spans(mask)
        start = stop = pending = consumed_bytes = 0
        limit = expected_words * 4

        def flush():
            nonlocal start, stop, pending
            complete = pending // 4
            offset = 0
            while offset < complete:
                if start == stop:
                    start, stop = next(spans)
                count = min(complete - offset, stop - start)
                self.value[start:start + count].add_(self._numeric[offset:offset + count], alpha=1.)
                start += count
                offset += count
            boundary = complete * 4
            available = pending
            pending -= boundary
            if pending:
                self._buffer[:pending] = self._buffer[boundary:available]

        for piece in pieces:
            consumed_bytes += len(piece)
            if consumed_bytes > limit:
                raise ValueError("Unexpected hybrid gradient byte count")
            if pending + len(piece) > len(self._buffer):
                flush()
            available = pending + len(piece)
            self._buffer[pending:available] = piece
            pending = available
        if consumed_bytes != limit:
            raise ValueError("Unexpected hybrid gradient byte count")
        flush()

    def _active_spans(self, mask):
        offset = 0
        beginning = None
        for size, active in zip(self.sizes, mask, strict=True):
            if active:
                if beginning is None:
                    beginning = offset
            elif beginning is not None:
                if beginning < offset:
                    yield beginning, offset
                beginning = None
            offset += size
        if beginning is not None and beginning < offset:
            yield beginning, offset


def _checked_chunks(chunks, count, size):
    seen = 0
    for chunk in chunks:
        seen += 1
        if seen > count or not 0 < len(chunk) <= size or (seen < count and len(chunk) != size):
            raise ValueError("Invalid multipart gradient chunk size")
        yield chunk
    if seen != count:
        raise ValueError("Incomplete multipart gradient")


def _pieces(data, size):
    for start in range(0, len(data), size):
        yield data[start:start + size]


def read_group(accumulator, store, key, max_chunks, read_chunks, parse_header, compressed_markers, *, manifest=None):
    """Drain a published raw group while retaining at most a bounded body window."""
    size = accumulator.chunk_size
    if manifest is None:
        manifest = store.get(key)
    count = 0
    try:
        if manifest[:1] == b"I":
            first, remaining = manifest[1:], ()
        elif manifest[:1] == b"C" and len(manifest) == 9:
            declared, = struct.unpack("<Q", manifest[1:])
            if not 1 <= declared <= max_chunks:
                raise ValueError("Invalid multipart gradient count")
            count = declared
            remaining = _checked_chunks(read_chunks(store, key, count), count, size)
            first = next(remaining)
            if len(first) < 4 or struct.unpack_from("<I", first)[0] > len(first) - 4:
                # Large legacy metadata can span multiple chunks. Consume its
                # frame before the next host instead of retaining it until reduction.
                first = b"".join(chain((first,), remaining))
                remaining = ()
        else:
            raise ValueError("Invalid hybrid Store message")
        header, end = parse_header(first)
        if type(header) is not dict:
            raise ValueError("Invalid grouped gradient header")
        if "error" in header:
            return header, 0, count
        if any(marker in header for marker in compressed_markers):
            raise ValueError("Unnegotiated compressed grouped gradient")
        mask = header.get("mask")
        if (type(mask) is not list or len(mask) != len(accumulator.sizes)
                or any(type(value) is not bool for value in mask)):
            raise ValueError("Unexpected hybrid gradient mask")
        words = accumulator.words if all(mask) else sum(
            span for span, active in zip(accumulator.sizes, mask, strict=True) if active)
        if count and (end + words*4 + size - 1) // size != count:
            raise ValueError("Invalid multipart gradient payload length")
        initial = _pieces(memoryview(first)[end:], size)
        accumulator.add(chain(initial, remaining), mask, words)
        return header, 4*words, count
    except (ValueError, struct.error) as exc:
        # The published count is retained so the normal collective can deliver
        # the error and retire this generation, without installing any staged gradients.
        return {"error": f"rank 0 could not read streamed grouped gradient: {exc}"}, 0, count
