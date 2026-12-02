"""Screen byte-exact weight deltas that move only blocks with changes."""

from hashlib import sha256
import struct
import zlib


_U32 = struct.Struct('<I')
_SPAN = struct.Struct('<II')
_MAX_SOURCE = 64 * 1024 * 1024
BLOCK = 4096


def _changed_spans(before, after):
    changed = []
    changed_bytes = 0
    for first in range(0,len(after),BLOCK):
        last = min(first + BLOCK,len(after))
        if before[first:last] == after[first:last]:
            continue
        changed_bytes += last-first
        if changed_bytes > len(after)//3:
            return None
        if changed and changed[-1][1] == first:
            changed[-1] = changed[-1][0], last
        else:
            changed.append((first,last))
    return changed


def _planes(np, before, after):
    base = np.frombuffer(before,np.uint8)
    values = np.frombuffer(after,np.uint8)
    return np.bitwise_xor(base,values).reshape(-1,4).T.copy(order='C')


def encode(np, before, after):
    """Return the new checksum and span payload, or decline a dense frame."""
    size = len(after)
    if not 0 < size <= _MAX_SOURCE or size % 4 or len(before) != size:
        return None
    spans = _changed_spans(before,after)
    if spans is None:
        return None
    directory = _U32.pack(len(spans)) + b''.join(
        _SPAN.pack(first//BLOCK,(last-first+BLOCK-1)//BLOCK) for first,last in spans)
    if not spans:
        return sha256(after).hexdigest(), directory
    old = b''.join(before[first:last] for first,last in spans)
    new = b''.join(after[first:last] for first,last in spans)
    planes = _planes(np,old,new)
    compressor = zlib.compressobj(1,zlib.DEFLATED,zlib.MAX_WBITS,zlib.DEF_MEM_LEVEL,zlib.Z_RLE)
    data = directory + compressor.compress(planes) + compressor.flush()
    return sha256(after).hexdigest(), data


def decode(np, before, payload, checksum):
    """Check bounded runs, reconstruct, and validate every byte of the result."""
    size = len(before)
    if not 0 < size <= _MAX_SOURCE or size % 4 or len(payload) < _U32.size:
        raise ValueError('Invalid sparse weight frame')
    blocks = (size+BLOCK-1)//BLOCK
    count, = _U32.unpack_from(payload)
    header = _U32.size + _SPAN.size*count
    if count > blocks or header > len(payload):
        raise ValueError('Invalid sparse weight directory')
    spans = []
    spread = 0
    previous_stop = -1
    for index in range(count):
        first, length = _SPAN.unpack_from(payload,_U32.size+_SPAN.size*index)
        end = first + length
        if length < 1 or first <= previous_stop or end > blocks:
            raise ValueError('Invalid sparse weight span')
        previous_stop = end
        start, stop = first*BLOCK,min(size,end*BLOCK)
        spans.append((start,stop))
        spread += stop-start
    if spread > size//3:
        raise ValueError('Sparse weight span bound exceeded')
    if not spans:
        if len(payload) != header or sha256(before).hexdigest() != checksum:
            raise ValueError('Invalid unchanged weight frame')
        return before
    inflater = zlib.decompressobj()
    raw = inflater.decompress(memoryview(payload)[header:],spread+1)
    if len(raw) != spread or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise ValueError('Invalid sparse weight body')
    delta = np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy(order='C').reshape(-1)
    old = b''.join(before[first:last] for first,last in spans)
    np.bitwise_xor(delta,np.frombuffer(old,np.uint8),out=delta)
    changed = memoryview(delta)
    output = bytearray(before)
    start = 0
    for first,last in spans:
        stop = start+last-first
        output[first:last] = changed[start:stop]
        start = stop
    if sha256(output).hexdigest() != checksum:
        raise ValueError('Sparse weight checksum mismatch')
    return bytes(output)
