"""An optional FEZ0 codec for exact little-endian FP32 gradient transport."""

import ctypes as ct
from functools import cache
from hashlib import sha256
import struct
import sys


_MAGIC = b"FEZ0"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_HEADER = struct.Struct("<4sI32sI")
MAX_RAW_BYTES = 64 << 20
_MAX_EXPONENT_BYTES = MAX_RAW_BYTES // 4


def _check_raw_size(size):
    if type(size) is not int or not 0 < size <= MAX_RAW_BYTES or size % 4:
        raise ValueError("Invalid FP32 frame size")


def _zstd_window_size(descriptor):
    base = 1 << (10 + (descriptor >> 3))
    return base + (base >> 3) * (descriptor & 7)


def _check_window(packet, start, length):
    # RFC 8878 bounds the history window with either one descriptor byte or,
    # for a single-segment frame, the frame content size validated by the provider.
    if length < 6 or packet[start:start + 4] != _ZSTD_MAGIC:
        raise ValueError("Expected a Zstd exponent frame")
    if not packet[start + 4] & 0x20 and _zstd_window_size(packet[start + 5]) > _MAX_EXPONENT_BYTES:
        raise ValueError("Zstd exponent window exceeds the supported size")


class PortableExponentZstd:
    def __init__(self, planes, zstd):
        self._planes = planes
        self._zstd = zstd
        self.provider = zstd.name

    def pack(self, raw, mode="exponent-zstd"):
        if type(raw) is not bytes or mode != "exponent-zstd":
            raise ValueError("Expected an immutable FP32 frame in FEZ0 mode")
        size = len(raw)
        _check_raw_size(size)
        words = size // 4
        compressed_start = _HEADER.size + 3 * words
        if compressed_start >= size:
            return None
        exponent = bytearray(words)
        # Byte budget is the raw length less one. Incompressible frames stay raw.
        packet = bytearray(size - 1)
        with memoryview(packet) as buffer:
            self._planes.split_into(raw, buffer[_HEADER.size:compressed_start], exponent)
            length = self._zstd.compress_into(exponent, buffer[compressed_start:])
            if length is None:
                return None
            _HEADER.pack_into(packet, 0, _MAGIC, size, sha256(raw).digest(), length)
            return bytes(buffer[:compressed_start + length])

    def unpack(self, packet, size):
        _check_raw_size(size)
        if type(packet) is not bytes or not _HEADER.size < len(packet) < size:
            raise ValueError("Invalid FEZ0 frame length")
        magic, declared_size, digest, length = _HEADER.unpack_from(packet)
        words = size // 4
        compressed_start = _HEADER.size + 3 * words
        if (magic != _MAGIC or declared_size != size or not 0 < length < words
                or compressed_start + length != len(packet)):
            raise ValueError("FEZ0 frame does not match the local FP32 layout")
        _check_window(packet, compressed_start, length)
        exponent = bytearray(words)
        self._zstd.decompress_into(packet, compressed_start, exponent)
        raw = bytearray(size)
        with memoryview(packet) as buffer:
            self._planes.merge_into(buffer[_HEADER.size:compressed_start], exponent, raw)
        if sha256(raw).digest() != digest:
            raise ValueError("FEZ0 gradient digest mismatch")
        return bytes(raw)


def _function(library, name, arguments, result):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


class _NativeZstd:
    name = "libzstd"

    def __init__(self, library):
        pointer, size = ct.c_void_p, ct.c_size_t
        self._compress = _function(library, "ZSTD_compress", (pointer, size, pointer, size, ct.c_int), size)
        self._decompress = _function(library, "ZSTD_decompress", (pointer, size, pointer, size), size)
        self._frame_size = _function(library, "ZSTD_findFrameCompressedSize", (pointer, size), size)
        self._content_size = _function(library, "ZSTD_getFrameContentSize", (pointer, size), ct.c_ulonglong)
        self._dictionary = _function(library, "ZSTD_getDictID_fromFrame", (pointer, size), ct.c_uint)

    @classmethod
    def discover(cls):
        if sys.platform == "darwin":
            libraries = ("/opt/homebrew/lib/libzstd.dylib", "/usr/local/lib/libzstd.dylib")
        elif sys.platform.startswith("linux"):
            libraries = ("libzstd.so.1",)
        else:
            libraries = ()
        for path in libraries:
            try:
                return cls(ct.CDLL(path))
            except (AttributeError, OSError):
                continue
        return None

    def compress_into(self, data, output):
        source = ct.c_ubyte.from_buffer(data)
        target = ct.c_ubyte.from_buffer(output)
        length = self._compress(ct.byref(target), len(output), ct.byref(source), len(data), 1)
        return length if 0 < length <= len(output) else None

    def decompress_into(self, packet, start, output):
        view = ct.c_char_p(packet)
        source = ct.cast(view, ct.c_void_p).value + start
        size = len(packet) - start
        if (self._content_size(source, size) != len(output) or self._dictionary(source, size)
                or self._frame_size(source, size) != size):
            raise ValueError("Expected one complete Zstd exponent frame of the declared size")
        target = ct.c_ubyte.from_buffer(output)
        if self._decompress(ct.byref(target), len(output), source, size) != len(output):
            raise ValueError("Invalid Zstd exponent contents")


class _PythonZstd:
    def compress_into(self, data, output):
        compressed = self.compress(data)
        if not 0 < len(compressed) <= len(output):
            return None
        output[:len(compressed)] = compressed
        return len(compressed)

    def decompress_into(self, packet, start, output):
        with memoryview(packet) as buffer:
            decoded = self.decompress(buffer[start:], len(output))
        if len(decoded) != len(output):
            raise ValueError("Invalid Zstd exponent contents")
        output[:] = decoded


class _StdlibZstd(_PythonZstd):
    name = "stdlib-zstd"

    def __init__(self, module):
        self._module = module

    @classmethod
    def discover(cls):
        from compression import zstd
        return cls(zstd)

    def compress(self, data):
        return self._module.compress(data, level=1)

    def decompress(self, data, size):
        zstd = self._module
        try:
            info = zstd.get_frame_info(data)
            if info.decompressed_size != size or info.dictionary_id:
                raise ValueError("Invalid declared Zstd exponent length or dictionary")
            decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 24})
            decoded = decoder.decompress(data, max_length=size + 1)
            if not decoder.eof or decoder.unused_data:
                raise ValueError("Expected one complete Zstd exponent frame")
            return decoded
        except (zstd.ZstdError, EOFError) as exc:
            raise ValueError("Invalid Zstd exponent contents") from exc


class _OptionalZstd(_PythonZstd):
    name = "python-zstandard"

    def __init__(self, module):
        self._module = module

    @classmethod
    def discover(cls):
        import zstandard
        return cls(zstandard)

    def compress(self, data):
        return self._module.ZstdCompressor(level=1, write_content_size=True).compress(data)

    def decompress(self, data, size):
        zstd = self._module
        try:
            info = zstd.get_frame_parameters(data)
            if info.content_size != size or info.dict_id or info.window_size > _MAX_EXPONENT_BYTES:
                raise ValueError("Invalid declared Zstd exponent length, dictionary, or window")
            return zstd.ZstdDecompressor().decompress(data, max_output_size=size, allow_extra_data=False)
        except zstd.ZstdError as exc:
            raise ValueError("Invalid Zstd exponent contents") from exc


@cache
def backend():
    if sys.byteorder != "little":
        return None
    try:
        from . import _exact_gradient_planes as planes
    except (ImportError, OSError):
        return None
    # Favor the native bounded-buffer path where available. Python modules
    # allow an optional installation on platforms without a system provider.
    sample = b"\x00\x00\x80\x3f" * 256
    for factory in (_NativeZstd, _StdlibZstd, _OptionalZstd):
        try:
            provider = factory.discover()
            if provider is None:
                continue
            codec = PortableExponentZstd(planes, provider)
            packet = codec.pack(sample)
            if packet is not None and codec.unpack(packet, len(sample)) == sample:
                return codec
        except (AttributeError, ImportError, OSError, TypeError, ValueError):
            continue
    return None
