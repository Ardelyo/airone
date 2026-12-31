"""A second, independent implementation of the parts of AIR2 patches that do not need a
DEFLATE recipe. It follows docs/format/air2.md and uses zlib to read the base file."""

import hashlib
import struct
import zlib

import zstandard

MASK = (1 << 64) - 1
PRIMES = (
    0x9E3779B185EBCA87,
    0xC2B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0x85EBCA77C2B2AE63,
    0x27D4EB2F165667C5,
)


def _rotate(x, by):
    return (x << by | x >> (64 - by)) & MASK


def _round(acc, value):
    return _rotate((acc + value * PRIMES[1]) & MASK, 31) * PRIMES[0] & MASK


def xxh64(data):
    p1, p2, p3, p4, p5 = PRIMES
    at = 0
    if len(data) >= 32:
        accs = [(p1 + p2) & MASK, p2, 0, -p1 & MASK]
        while at + 32 <= len(data):
            values = struct.unpack_from("<4Q", data, at)
            accs = [_round(a, v) for a, v in zip(accs, values)]
            at += 32
        h = sum(_rotate(a, by) for a, by in zip(accs, (1, 7, 12, 18))) & MASK
        for a in accs:
            h = ((h ^ _round(0, a)) * p1 + p4) & MASK
    else:
        h = p5
    h = (h + len(data)) & MASK
    while at + 8 <= len(data):
        h ^= _round(0, struct.unpack_from("<Q", data, at)[0])
        h = (_rotate(h, 27) * p1 + p4) & MASK
        at += 8
    if at + 4 <= len(data):
        h ^= struct.unpack_from("<I", data, at)[0] * p1 & MASK
        h = (_rotate(h, 23) * p2 + p3) & MASK
        at += 4
    for byte in data[at:]:
        h = _rotate(h ^ byte * p5 & MASK, 11) * p1 & MASK
    h = (h ^ h >> 33) * p2 & MASK
    h = (h ^ h >> 29) * p3 & MASK
    return h ^ h >> 32


# Numbers


def varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    return bytes(out) + bytes([n])


def zigzag(n):
    return varint(2 * n if n >= 0 else -2 * n - 1)


class Numbers:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, n):
        self.at += n
        return self.data[self.at - n : self.at]

    def varint(self):
        n = shift = 0
        while True:
            byte = self.take(1)[0]
            n |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return n

    def zigzag(self):
        n = self.varint()
        return -(n + 1) // 2 if n & 1 else n // 2


# Segments: (path, start, length), path = [(position, length, is_png), ...]


def inflate(data, limit):
    """At most `limit` bytes of a raw DEFLATE stream; raises zlib.error like zlib."""
    decoder = zlib.decompressobj(-15)
    out = decoder.decompress(data, limit) if limit else b""
    while len(out) < limit and not decoder.eof:
        more = decoder.decompress(decoder.unconsumed_tail, limit - len(out))
        if not more:
            break
        out += more
    return out


def segment(base, path, start, length):
    content = base
    for level, (position, size, png) in enumerate(path, 1):
        stream = content[position : position + size]
        if png:
            joined, at = b"", 0
            while at < len(stream):
                n = struct.unpack_from(">I", stream, at)[0]
                assert stream[at + 4 : at + 8] == b"IDAT"
                joined += stream[at + 8 : at + 8 + n]
                at += n + 12
            stream = joined[2:-4]
        content = inflate(stream, 1 << 26 if level < len(path) else start + length)
    assert start + length <= len(content)
    return content[start : start + length]


def window(base, segments):
    return b"".join(segment(base, *s) for s in segments)


def base_block(base, segments):
    out = struct.pack("<Q", len(base)) + hashlib.sha256(base).digest()
    out += varint(len(segments))
    ends = [0] * 5
    for path, start, length in segments:
        out += varint(len(path))
        for level, (position, size, png) in enumerate(path, 1):
            out += zigzag(position - ends[level]) + varint(2 * size + png)
            ends[level] = position + size
        if path:
            out += varint(start)
        else:
            out += zigzag(start - ends[0])
            ends[0] = start + length
        out += varint(length)
    return out


def read_base_block(data):
    numbers = Numbers(data)
    size, sha256 = struct.unpack("<Q", numbers.take(8))[0], numbers.take(32)
    segments, ends = [], [0] * 5
    for _ in range(numbers.varint()):
        path = []
        for level in range(1, numbers.varint() + 1):
            position = ends[level] + numbers.zigzag()
            length = numbers.varint()
            path.append((position, length // 2, length % 2 == 1))
            ends[level] = position + length // 2
        start = numbers.varint() if path else ends[0] + numbers.zigzag()
        length = numbers.varint()
        if not path:
            ends[0] = start + length
        segments.append((path, start, length))
    assert numbers.at == len(data)
    return size, sha256, segments


# Files


def block(kind, original_len, stored, codec=0):
    head = struct.pack("<4B3I", kind, 0, codec, 0, original_len, len(stored), 0)
    return head + struct.pack("<Q", xxh64(head + stored)) + stored


def _dictionary(content):
    kind = zstandard.DICT_TYPE_RAWCONTENT
    return zstandard.ZstdCompressionDict(content, dict_type=kind) if content else None


def add(a, b):
    assert len(a) == len(b) > 0
    return bytes((x + y) % 256 for x, y in zip(a, b))


def write_patch(base, segments, groups, use_windows=True):
    """`groups`: ((first, end), new bytes, operations), an operation is a length of new
    bytes, a (position, length) of the base file, or ("add", position, length) for new
    bytes that are the sum of the window and the next ones in `new bytes`. With `use_windows=False` the content
    does not refer to the windows, but a reader still has to read them."""
    result, index = b"", b""
    parts = base_block(base, segments)
    body = block(4, len(parts), parts)
    for number, ((first, end), content, operations) in enumerate(groups):
        recipe, last, start = b"", 0, len(result)
        added, view = 0, window(base, segments[first:end]) if use_windows else b""
        rest = content
        for op in operations:
            if isinstance(op, int):
                recipe += b"\x01\x00" + varint(op)
                result, rest = result + rest[:op], rest[op:]
            elif op[0] == "add":
                _, position, length = op
                recipe += b"\x06\x00" + zigzag(position - added) + varint(length)
                added = position + length
                result += add(rest[:length], view[position:added])
                rest = rest[length:]
            else:
                recipe += b"\x05" + zigzag(op[0] - last) + varint(op[1])
                last = op[0] + op[1]
                result += base[op[0] : last]
        numbers = varint(first) + varint(end - first) + varint(len(content))
        numbers += bytes(7) + varint(len(recipe))
        compressor = zstandard.ZstdCompressor(
            level=3,
            dict_data=_dictionary(view),
            write_dict_id=False,
        )
        frame = compressor.compress(content + recipe)
        index += varint(32 + len(body)) + varint(start) + varint(len(result) - start)
        index += varint(number)
        body += block(5, len(content + recipe), numbers + frame, codec=1)
    head = b"AIR2\x01\x01\0\0" + struct.pack("<QI", len(result), 1 << 25) + b"\1\1\0\0"
    head += struct.pack("<Q", xxh64(head))
    footer = varint(len(groups)) + index + hashlib.sha256(result).digest()
    trailer = struct.pack("<Q", 32 + len(body)) + b"AIR2END\0"
    return result, head + body + block(3, len(footer), footer) + trailer


def read_patch(patch, base):
    """Raises NotImplementedError for operations other than RAW, COPY and ADD."""
    assert patch[:6] == b"AIR2\x01\x01"
    at, out, segments = 32, b"", None
    while True:
        kind, _, codec, _, length, stored_len, _ = struct.unpack_from("<4B3I", patch, at)
        stored = patch[at + 24 : at + 24 + stored_len]
        assert struct.unpack_from("<Q", patch, at + 16)[0] == xxh64(patch[at : at + 16] + stored)
        at += 24 + stored_len
        if kind >= 128:
            continue
        if kind == 3:
            assert hashlib.sha256(out).digest() == stored[-32:]
            return out
        if kind == 4:
            data = zstandard.ZstdDecompressor().decompress(stored) if codec else stored
            size, sha256, segments = read_base_block(data)
            assert (size, sha256) == (len(base), hashlib.sha256(base).digest())
            continue
        numbers = Numbers(stored)
        first, count = numbers.varint(), numbers.varint()
        lane_lens = [numbers.varint() for _ in range(8)]
        numbers.varint()
        data = stored[numbers.at :]
        assert first + count <= len(segments)
        view = window(base, segments[first : first + count])
        if codec:
            dictionary = _dictionary(view)
            decompressor = zstandard.ZstdDecompressor(
                dict_data=dictionary, max_window_size=1 << 27
            )
            data = decompressor.decompress(data)
        assert len(data) == length
        numbers, last, added = Numbers(data), 0, 0
        lanes = [numbers.take(n) for n in lane_lens]
        while numbers.at < len(data):
            op = numbers.take(1)[0]
            if op == 1:
                lane = numbers.take(1)[0]
                n = numbers.varint()
                out, lanes[lane] = out + lanes[lane][:n], lanes[lane][n:]
            elif op == 5:
                start = last + numbers.zigzag()
                last = start + numbers.varint()
                out += base[start:last]
            elif op == 6:
                lane = numbers.take(1)[0]
                start = added + numbers.zigzag()
                n = numbers.varint()
                added = start + n
                out += add(lanes[lane][:n], view[start:added])
                lanes[lane] = lanes[lane][n:]
            else:
                raise NotImplementedError(f"operation {op}")
