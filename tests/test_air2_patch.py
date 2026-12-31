"""The Rust core against the independent reader and writer in air2_reference.py."""

import io
import random
import struct
import zlib

import pytest

core = pytest.importorskip("airone_core")
reference = pytest.importorskip("air2_reference")


def unpack(patch, base):
    out = io.BytesIO()
    core.unpack(io.BytesIO(patch), out, base=io.BytesIO(base))
    return out.getvalue()


def text(rng, size):
    words = [bytes(rng.choices(b"abcdefghijklmnop", k=rng.randint(2, 9))) for _ in range(400)]
    return b" ".join(rng.choices(words, k=size // 4))[:size]


def raw_deflate(data, level=6, strategy=zlib.Z_DEFAULT_STRATEGY):
    encoder = zlib.compressobj(level, zlib.DEFLATED, -15, 8, strategy)
    return encoder.compress(data) + encoder.flush()


def idat(data):
    return struct.pack(">I", len(data)) + b"IDAT" + data + b"crc?"


def test_hash_of_the_reference():
    assert reference.xxh64(b"") == 0xEF46DB3751D8E999
    assert reference.xxh64(b"abc") == 0x44BC2CF5AD770999


def test_windows_agree():
    rng = random.Random(1)
    inner = text(rng, 60_000)
    packed = raw_deflate(inner)
    middle = b"head" + packed + text(rng, 5000)
    outer = raw_deflate(middle, 1)
    zlib_stream = zlib.compress(text(rng, 40_000))
    cuts = [0, 1, 1, 700, 9000, len(zlib_stream)]
    png = b"".join(idat(zlib_stream[a:b]) for a, b in zip(cuts, cuts[1:]))
    base = b"start" + outer + png + text(rng, 3000)
    one = (5, len(outer), False)
    two = (4, len(packed), False)
    image = (5 + len(outer), len(png), True)
    sizes = [([], len(base)), ([one], len(middle)), ([one, two], 60_000), ([image], 40_000)]
    for _ in range(20):
        segments = []
        for _ in range(rng.randint(1, 12)):
            path, size = rng.choice(sizes)
            start = rng.randrange(size)
            segments.append((path, start, rng.randint(1, min(9000, size - start))))
        cut = rng.randint(0, len(segments))
        ranges = [(0, cut), (rng.randint(0, cut), len(segments))]
        groups = []
        for first, end in ranges:
            # Just what the window contains, so a wrong window means a wrong result
            content = reference.window(base, segments[first:end]) or b"x"
            operations = [len(content), (3, 9), (0, 5)]
            if len(content) > 60:
                content = content[:-60] + bytes(rng.choices(range(4), k=60))
                operations = [("add", 20, 30), len(content) - 60, ("add", 7, 30), *operations[1:]]
            groups.append(((first, end), content, operations))
        expected, patch = reference.write_patch(base, segments, groups)
        assert unpack(patch, base) == expected
        assert reference.read_patch(patch, base) == expected
        assert core.info(io.BytesIO(patch))["original_size"] == len(expected)


def test_the_reference_reads_what_the_core_writes():
    rng = random.Random(3)
    old = bytes(rng.choices(range(256), k=50_000))
    new = bytearray(old[2000:])
    for at in range(0, len(new), 45):
        new[at] = (new[at] + 1) % 256
    out = io.BytesIO()
    size = core.pack_patch(old, bytes(new), out)
    assert size == len(out.getvalue()) < 5000
    assert reference.read_patch(out.getvalue(), old) == new


class Bits:
    def __init__(self):
        self.value = self.count = 0

    def add(self, value, count):
        self.value |= value << self.count
        self.count += count
        return self

    def bytes(self):
        return self.value.to_bytes((self.count + 7) // 8, "little") + bytes(4)


def dynamic(literal_lens, distance_lens):
    """The header of a dynamic block with all code lengths written as 4 or 5 bits."""
    order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    bits = Bits().add(1, 1).add(2, 2)
    bits.add(len(literal_lens) - 257, 5).add(len(distance_lens) - 1, 5).add(15, 4)
    for symbol in order:
        bits.add(4 if symbol < 16 else 0, 3)
    for length in literal_lens + distance_lens:
        bits.add(int(f"{length:04b}"[::-1], 2), 4)
    return bits


def strange_streams():
    end = [0] * 256
    yield "one code for the end", dynamic([1] + end[1:] + [1], [0]).add(0, 1).add(1, 1)
    yield "no distance codes", dynamic([1] + end[1:] + [1], [0]).add(0, 3).add(1, 1)
    yield "one distance code", dynamic([1] + end[1:] + [1], [1]).add(0, 3).add(1, 1)
    yield "incomplete literals", dynamic([2] + end[1:] + [2], [0]).add(0, 4).add(2, 2)
    yield "too many codes", dynamic([1, 1] + end[2:] + [1], [0]).add(0, 4)
    yield "incomplete distances", dynamic([1] + end[1:] + [1], [2, 2, 2]).add(0, 3).add(1, 1)
    yield "288 literals", dynamic([1] + end[1:] + [1] + [0] * 31, [0]).add(0, 3).add(1, 1)
    yield "32 distances", dynamic([1] + end[1:] + [1], [0] * 32).add(0, 3).add(1, 1)
    yield "no end code", dynamic([1, 1] + end[2:] + [0], [0]).add(0, 9)
    # Fixed codes: length 3 (0000001), distance 1 (00000)
    yield "distance before the start", Bits().add(1, 1).add(1, 2).add(0x40, 7).add(0, 5).add(0, 7)
    yield "symbol 286", Bits().add(1, 1).add(1, 2).add(0b01100011, 8).add(0, 12)
    yield "block type 3", Bits().add(1, 1).add(3, 2)


def is_valid(stream, length):
    """Whether zlib reads this stream to its end, with at least `length` bytes."""
    decoder = zlib.decompressobj(-15)
    try:
        return len(decoder.decompress(stream)) >= length and decoder.eof
    except zlib.error:
        return False


def check_stream(stream, length):
    """"valid" if zlib accepts the stream. Then the core has to give the same content.
    Otherwise it may refuse the stream ("refused") or be more tolerant, but if it can read
    the segment, it has to give what zlib gives."""
    base = stream + b"."
    segments = [([(0, len(stream), False)], 0, length)]
    try:
        content, use_windows = reference.window(base, segments), True
    except (zlib.error, AssertionError):
        content, use_windows = b"x" * length, False
    groups = [((0, 1), content, [length])]
    expected, patch = reference.write_patch(base, segments, groups, use_windows)
    valid = is_valid(stream, length)
    try:
        assert unpack(patch, base) == expected
    except core.DamagedError as error:
        assert "stream" in str(error)
        assert not valid
        return "refused"
    return "valid" if valid else "tolerated"


def test_strange_streams():
    results = {name: check_stream(bits.bytes(), 1) for name, bits in strange_streams()}
    valid = {"one code for the end", "no distance codes", "one distance code"}
    assert {name for name, result in results.items() if result == "valid"} == valid
    assert results["distance before the start"] == "refused"
    assert results["block type 3"] == "refused"
    print(results)


def test_damaged_streams():
    rng = random.Random(2)
    results = []
    for i in range(1000):
        data = text(rng, rng.randint(50, 3000))
        strategy = rng.choice([zlib.Z_DEFAULT_STRATEGY, zlib.Z_FIXED, zlib.Z_HUFFMAN_ONLY])
        stream = bytearray(raw_deflate(data, rng.randint(0, 9), strategy))
        if i % 4:
            stream[rng.randrange(len(stream))] ^= 1 << rng.randrange(8)
        results.append(check_stream(bytes(stream), rng.randint(1, len(data))))
    counts = {result: results.count(result) for result in set(results)}
    assert counts["valid"] > 250 and counts["refused"] > 50, counts
    print(counts)


def test_a_patch_needs_its_base():
    base = b"some older version" * 20
    expected, patch = reference.write_patch(base, [], [((0, 0), b"new", [3, (0, 100)])])
    assert unpack(patch, base) == expected
    with pytest.raises(core.BaseError, match="only holds changes") as error:
        core.unpack(io.BytesIO(patch), io.BytesIO())
    size, sha256 = error.value.args[1:]
    assert (size, sha256) == core.info(io.BytesIO(patch))["base"]
    assert size == len(base) and len(sha256) == 64
    with pytest.raises(core.BaseError, match="not the older version"):
        unpack(patch, base[1:])
