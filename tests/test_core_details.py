"""Details of the codecs, containers, collections and commands that users depend on."""

import errno
import os
import random
import shutil
import tracemalloc

import pytest
import zstandard
from click.testing import CliRunner

from airone.analysis.engine import AnalysisEngine
from airone.benchmarks.runner import BenchmarkRunner
from airone.cli.main import cli
from airone.collection.delta import DeltaCollectionEncoder, DeltaEncoder
from airone.collection.lsh import LSHIndex, MinHasher, ScalableCollectionAnalyser
from airone.collection.optimizer import CollectionOptimizer, ContentAddressableStorage
from airone.compressors.base import CompressionResult
from airone.compressors.traditional.brotli import BrotliCompressor
from airone.compressors.traditional.lzma import LZMACompressor
from airone.compressors.traditional.zstd import ZstdCompressor
from airone.core.atomic import atomic_write
from airone.core.file_format import AirFileFormat
from airone.core.streaming import StreamingCompressor
from airone.exceptions import CompressionError, DecompressionError
from airone.orchestrator.orchestrator import CompressionOrchestrator, _build_default_registry
from airone.strategy.registry import StrategyRegistry
from airone.strategy.selector import StrategySelector

TEXT = b"AirOne keeps every byte. " * 200
CODECS = [ZstdCompressor(), BrotliCompressor(), LZMACompressor()]
CODEC_IDS = ["zstd", "brotli", "lzma"]


def random_bytes(seed, size):
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(size))


def analyse(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    return AnalysisEngine().analyse(str(tmp_path / name))


# --- codecs ------------------------------------------------------------------

def test_zstd_data_without_a_stored_size_is_read():
    writer = zstandard.ZstdCompressor().compressobj()
    packed = writer.compress(TEXT) + writer.flush()
    assert ZstdCompressor().decompress_limited(packed, {}, len(TEXT)) == TEXT


@pytest.mark.parametrize("codec", CODECS, ids=CODEC_IDS)
def test_data_cut_off_anywhere_is_refused(codec):
    packed = codec.compress(TEXT).compressed_data
    for length in range(len(packed)):
        with pytest.raises(DecompressionError):
            codec.decompress(packed[:length], {})
        with pytest.raises(DecompressionError):
            codec.decompress_limited(packed[:length], {}, len(TEXT))


@pytest.mark.parametrize("codec", CODECS, ids=CODEC_IDS)
def test_foreign_data_is_refused(codec):
    with pytest.raises(DecompressionError):
        codec.decompress(b"this was never compressed", {})
    with pytest.raises(DecompressionError):
        codec.decompress_limited(b"this was never compressed", {}, 1000)


@pytest.mark.parametrize("codec", CODECS, ids=CODEC_IDS)
def test_estimated_ratio_falls_when_the_data_gets_more_random(tmp_path, codec):
    """2, 4, 6 and 8 bits of entropy per byte"""
    estimates = [
        codec.estimate_ratio(analyse(tmp_path, "f", bytes(range(2 ** bits)) * 2 ** (12 - bits)))
        for bits in (2, 4, 6, 8)
    ]
    assert estimates == sorted(estimates, reverse=True)
    assert estimates[0] > estimates[-1] >= 1
    assert codec.estimate_ratio(None) >= 1


def test_brotli_is_only_offered_for_text(tmp_path):
    codec = BrotliCompressor()
    assert codec.can_handle(analyse(tmp_path, "a.json", b'{"a": 1}'))
    assert not codec.can_handle(analyse(tmp_path, "a.png", b"\x89PNG\r\n\x1a\n" + bytes(50)))
    assert codec.can_handle(None)


@pytest.mark.parametrize("make", [
    lambda: BrotliCompressor(quality=12), lambda: BrotliCompressor(quality=-1),
    lambda: LZMACompressor(preset=10), lambda: LZMACompressor(preset=-1),
])
def test_impossible_levels_are_refused(make):
    with pytest.raises(ValueError, match="must be 0"):
        make()


# --- containers --------------------------------------------------------------

def test_validate_tells_good_from_damaged_containers(tmp_path):
    path = tmp_path / "x.air"
    AirFileFormat.write(path, ZstdCompressor().compress(TEXT))
    good = path.read_bytes()
    assert AirFileFormat.validate(path)
    for damaged in (good[:-1], good[:100], b"", b"AIRX" + good[4:]):
        path.write_bytes(damaged)
        assert not AirFileFormat.validate(path)


def test_container_can_be_read_from_a_pipe(tmp_path):
    AirFileFormat.write(tmp_path / "x.air", ZstdCompressor().compress(TEXT))
    reader, writer = os.pipe()
    os.write(writer, (tmp_path / "x.air").read_bytes())
    os.close(writer)
    container = AirFileFormat.read(reader)
    assert container["original_size"] == len(TEXT)
    assert ZstdCompressor().decompress(container["compressed_data"], {}) == TEXT


def test_failed_restore_of_the_old_content_says_where_it_is(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old content")
    real_copy = shutil.copyfile

    def busy(source, target):
        raise OSError(errno.EBUSY, "Device or resource busy", source)

    def broken_disk(source, target):
        if os.path.basename(target) == "out":
            raise OSError(errno.EIO, "Input/output error")
        return real_copy(source, target)

    monkeypatch.setattr(os, "replace", busy)
    monkeypatch.setattr(shutil, "copyfile", broken_disk)
    with pytest.raises(OSError, match="previous content is saved in") as error:
        with atomic_write(tmp_path / "out") as fh:
            fh.write(b"new content")
    (backup,) = tmp_path.glob("*.old")
    assert str(backup) in error.value.strerror
    assert backup.read_bytes() == b"old content"


def test_stream_window_that_does_not_exist(tmp_path):
    (tmp_path / "in").write_bytes(TEXT)
    stream = StreamingCompressor(window_size=3000)
    stream.compress_file(str(tmp_path / "in"), str(tmp_path / "s.air"))
    assert stream.decompress_window(str(tmp_path / "s.air"), 1) == TEXT[3000:]
    with pytest.raises(DecompressionError, match="out of range"):
        stream.decompress_window(str(tmp_path / "s.air"), 2)


def test_stopped_stream_compression_leaves_nothing_behind(tmp_path):
    (tmp_path / "in").write_bytes(TEXT)

    def stop(done, total, ratio):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        StreamingCompressor(window_size=3000).compress_file(
            str(tmp_path / "in"), str(tmp_path / "s.air"), progress_cb=stop)
    assert os.listdir(tmp_path) == ["in"]


def test_stream_compression_that_cannot_start_deletes_nothing(tmp_path):
    (tmp_path / "folder").mkdir()
    (tmp_path / "s.air.stream").write_bytes(b"belongs to the user")
    with pytest.raises(OSError):
        StreamingCompressor().compress_file(str(tmp_path / "folder"), str(tmp_path / "s.air"))
    assert (tmp_path / "s.air.stream").read_bytes() == b"belongs to the user"


# --- choosing a strategy -----------------------------------------------------

class CrashingCompressor(ZstdCompressor):
    name = "semantic_json"

    def compress(self, data, analysis=None):
        raise ZeroDivisionError("bug in a strategy")


def test_a_crashing_strategy_does_not_stop_the_compression(tmp_path):
    registry = StrategyRegistry()
    registry.register(CrashingCompressor())
    registry.register(ZstdCompressor())
    data = b'[{"id": 1}]' * 50
    (tmp_path / "a.json").write_bytes(data)
    orchestrator = CompressionOrchestrator(registry)
    result = orchestrator.compress_file(str(tmp_path / "a.json"), str(tmp_path / "a.air"))
    assert result.strategy_name == "traditional_zstd"
    orchestrator.decompress_file(str(tmp_path / "a.air"), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == data


def test_no_file_is_written_when_every_strategy_fails(tmp_path):
    registry = StrategyRegistry()
    registry.register(CrashingCompressor())
    (tmp_path / "a.json").write_bytes(b"[]")
    with pytest.raises(CompressionError, match="All strategies failed"):
        CompressionOrchestrator(registry).compress_file(
            str(tmp_path / "a.json"), str(tmp_path / "a.air"))
    assert os.listdir(tmp_path) == ["a.json"]


@pytest.mark.parametrize("name, data", [
    ("drawing.dxf", b"0\nSECTION\n2\nHEADER\n0\nENDSEC\n0\nEOF\n" * 20),
    ("scan.dcm", bytes(128) + b"DICM" + bytes(range(256)) * 4),
    ("broken.png", b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4),
])
def test_files_without_a_strategy_of_their_own_use_zstd(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    orchestrator = CompressionOrchestrator()
    result = orchestrator.compress_file(str(tmp_path / name), str(tmp_path / "x.air"))
    assert result.strategy_name == "traditional_zstd"
    orchestrator.decompress_file(str(tmp_path / "x.air"), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == data


def test_selector_offers_each_file_type_its_strategy_first(tmp_path):
    selector = StrategySelector(_build_default_registry())
    for name, data, expected in [
        ("a.csv", b"id,name\n1,a\n2,b\n", ["semantic_json", "traditional_zstd"]),
        ("a.pdf", b"%PDF-1.4\n%%EOF\n", ["semantic_pdf", "traditional_zstd"]),
        ("a.txt", TEXT, ["traditional_zstd"]),
        ("a.dxf", b"0\nEOF\n", ["traditional_zstd"]),
    ]:
        candidates = selector.select(analyse(tmp_path, name, data))
        assert [c.strategy_name for c in candidates] == expected, name


def test_old_file_does_not_replace_other_content_of_the_same_length(tmp_path):
    AirFileFormat.write(tmp_path / "old.air", ZstdCompressor().compress(b"version 1"))
    (tmp_path / "old").write_bytes(b"version 2")
    with pytest.raises(DecompressionError, match="already exists"):
        CompressionOrchestrator().decompress_file(str(tmp_path / "old.air"), str(tmp_path / "old"))
    assert (tmp_path / "old").read_bytes() == b"version 2"


def test_ratio_of_a_result_without_data():
    assert CompressionResult(b"", 100, 25, "x", 0.0, {}).ratio == 4
    assert CompressionResult(b"", 100, 0, "x", 0.0, {}).ratio == 0


def test_benchmark_goes_on_after_a_crashing_strategy(tmp_path, capsys):
    registry = StrategyRegistry()
    registry.register(CrashingCompressor())
    registry.register(ZstdCompressor())
    (tmp_path / "a.txt").write_bytes(TEXT)
    report = BenchmarkRunner(registry).run([str(tmp_path / "a.txt")])
    failed, worked = report.records
    assert failed.error == "bug in a strategy"
    assert worked.error is None and worked.lossless_verified
    report.print_table()
    assert "ERROR: bug in a strategy" in capsys.readouterr().out


def test_benchmark_stops_measuring_memory_after_a_crash(tmp_path):
    registry = StrategyRegistry()
    registry.register(CrashingCompressor())
    (tmp_path / "a.txt").write_bytes(TEXT)
    BenchmarkRunner(registry).run([str(tmp_path / "a.txt")])
    assert not tracemalloc.is_tracing()


# --- deltas ------------------------------------------------------------------

# Zstandard takes a reference that starts like this for a dictionary file, which
# it is not, so the encoder has to use its second method
LOOKS_LIKE_A_DICTIONARY = b"\x37\xa4\x30\xec" + TEXT
CHANGED = TEXT[:1000] + b"something new" + TEXT[1100:]
REFERENCES = pytest.mark.parametrize("reference, method", [
    (TEXT, "zstd_dict"), (LOOKS_LIKE_A_DICTIONARY, "xor_rle")], ids=["zstd_dict", "xor_rle"])


@REFERENCES
@pytest.mark.parametrize("target", [CHANGED, CHANGED * 3, b"short", b""],
                         ids=["changed", "longer", "shorter", "empty"])
def test_delta_round_trip(reference, method, target):
    delta, metadata = DeltaEncoder().encode(reference, target)
    assert metadata.delta_method == method
    assert metadata.target_size == len(target)
    assert DeltaEncoder().decode(delta, reference, metadata) == target


@REFERENCES
def test_damaged_deltas_are_refused(reference, method):
    delta, metadata = DeltaEncoder().encode(reference, CHANGED)
    for length in range(len(delta)):
        with pytest.raises(DecompressionError):
            DeltaEncoder().decode(delta[:length], reference, metadata)
    # From byte 16 on, because the start contains the size of the memory to reserve
    for position in range(16, len(delta)):
        damaged = bytearray(delta)
        damaged[position] ^= 0x10
        try:
            assert DeltaEncoder().decode(bytes(damaged), reference, metadata) == CHANGED
        except DecompressionError:
            pass


def test_delta_with_an_unknown_method_is_refused():
    delta, metadata = DeltaEncoder().encode(TEXT, CHANGED)
    metadata.delta_method = "from the future"
    with pytest.raises(DecompressionError, match="Unknown delta method: from the future"):
        DeltaEncoder().decode(delta, TEXT, metadata)


def test_delta_bundle_does_not_invent_files():
    encoder = DeltaCollectionEncoder()
    bundle = encoder.encode_collection({"a": TEXT, "b": CHANGED})
    with pytest.raises(DecompressionError, match="'c' not found"):
        encoder.decode_file(bundle, "c")


# --- collections -------------------------------------------------------------

def write_blocks(folder, **contents):
    """One file per argument; every letter of its value becomes a block of 100 bytes."""
    paths = []
    for name, letters in contents.items():
        (folder / name).write_bytes(b"".join(letter.encode() * 100 for letter in letters))
        paths.append(str(folder / name))
    return paths


def test_collection_statistics(tmp_path):
    result = CollectionOptimizer(block_size=100).optimize_collection(
        write_blocks(tmp_path, one="ABCD", two="ABCE", three="AA"))
    stats = result.stats
    assert (stats.total_original_size, stats.total_unique_size) == (1000, 500)
    assert (stats.block_count, stats.duplicate_blocks) == (5, 5)
    assert (stats.dedup_ratio, stats.space_saved_bytes, stats.space_saved_pct) == (2, 500, 50)


def test_empty_collection_saves_nothing():
    stats = CollectionOptimizer().optimize_collection([]).stats
    assert stats.space_saved_pct == 0
    assert "Files        : 0" in stats.summary()


def test_similarity_is_the_share_of_common_blocks(tmp_path):
    report = CollectionOptimizer(block_size=100).analyse_similarity(
        write_blocks(tmp_path, one="AB", two="BC", three="ABAB", four="D"))
    assert report["files"] == ["one", "two", "three", "four"]
    assert report["matrix"] == [
        [1, 1 / 3, 1, 0],
        [1 / 3, 1, 1 / 3, 0],
        [1, 1 / 3, 1, 0],
        [0, 0, 0, 1],
    ]


def test_missing_block_is_an_error_and_not_a_shorter_file(tmp_path):
    (path,) = write_blocks(tmp_path, one="ABC")
    optimizer = CollectionOptimizer(block_size=100)
    collection = optimizer.optimize_collection([path])
    assert optimizer.reconstruct_file(collection, 0) == b"A" * 100 + b"B" * 100 + b"C" * 100
    del collection.block_store[collection.file_recipes[0].block_hashes[1]]
    with pytest.raises(KeyError, match="Missing block"):
        optimizer.reconstruct_file(collection, 0)

    recipe = ContentAddressableStorage(block_size=100).add_file(path)
    with pytest.raises(KeyError, match="not found in store"):
        ContentAddressableStorage(block_size=100).reconstruct_file(recipe)


@pytest.mark.parametrize("second", [TEXT, random_bytes(1, 2000)], ids=["same", "changed"])
def test_a_name_that_is_indexed_twice_is_not_its_own_pair(second):
    index = LSHIndex()
    index.add("a", TEXT)
    index.add("a", second)
    index.add("b", second)
    (pair,) = index.find_similar_pairs()
    assert {pair.file_a, pair.file_b} == {"a", "b"}
    assert pair.estimated_jaccard == 1
    assert index.indexed_count == 2


def test_only_pairs_above_the_threshold_are_found():
    data = random_bytes(5, 3000)
    index = LSHIndex()
    index.add("a", data)
    index.add("copy", data)
    index.add("other end", data[:2100] + bytes(900))
    assert len(index.find_similar_pairs(threshold=0.4)) == 3
    (pair,) = index.find_similar_pairs(threshold=0.95)
    assert {pair.file_a, pair.file_b} == {"a", "copy"}


def test_files_shorter_than_one_shingle_are_compared_as_a_whole():
    hasher = MinHasher()
    signature = hasher.signature(b"abc")
    assert hasher.jaccard_estimate(signature, hasher.signature(b"abc")) == 1
    assert hasher.jaccard_estimate(signature, hasher.signature(b"abd")) < 0.1


def test_signature_with_short_shingles():
    hasher = MinHasher(num_permutations=16, shingle_size=4)
    shingles = [int.from_bytes(part, "little") for part in (b"some", b" sho", b"rt t", b"ext.")]
    prime = 2 ** 31 - 1
    assert hasher.signature(b"some short text.").tolist() == [
        min((int(a) * x + int(b)) % prime for x in shingles)
        for a, b in zip(hasher._a, hasher._b)
    ]


def test_large_files_are_compared_by_their_start_middle_and_end(tmp_path):
    data = random_bytes(2, 40_000)
    for name, content in [
        ("original", data), ("copy", data),
        ("other_end", data[:-900] + random_bytes(3, 900)),
        ("unrelated", random_bytes(4, 40_000)),
    ]:
        (tmp_path / name).write_bytes(content)
    names = ["original", "copy", "other_end", "unrelated", "missing"]
    analyser = ScalableCollectionAnalyser(sample_bytes=3000)
    analyser.ingest_files([str(tmp_path / name) for name in names])

    (cluster,) = analyser.find_clusters(threshold=0.4)
    assert sorted(map(os.path.basename, cluster.members)) == ["copy", "original", "other_end"]
    found = {
        frozenset(map(os.path.basename, (pair.file_a, pair.file_b))): pair.estimated_jaccard
        for pair in analyser.find_similar_pairs(threshold=0.4)
    }
    assert found[frozenset({"original", "copy"})] == 1
    # 525 of the 750 shingles are the same, so 525 / (750 + 225) of all of them
    assert found[frozenset({"original", "other_end"})] == pytest.approx(0.54, abs=0.15)


# --- command line ------------------------------------------------------------

def test_decompress_command_wants_an_air_file(tmp_path):
    (tmp_path / "a.txt").write_bytes(TEXT)
    result = CliRunner().invoke(cli, ["decompress", str(tmp_path / "a.txt")])
    assert result.exit_code == 1
    assert "Error: Input file must have .air extension." in result.output
    assert (tmp_path / "a.txt").read_bytes() == TEXT


def test_compress_command_shows_errors_without_a_traceback(tmp_path):
    (tmp_path / "a.txt").write_bytes(TEXT)
    output = tmp_path / "missing" / "a.air"
    result = CliRunner().invoke(cli, ["compress", str(tmp_path / "a.txt"), "-o", str(output)])
    assert result.exit_code == 1
    assert "Error: " in result.output and "No such file or directory" in result.output
    assert "Compression Complete" not in result.output


def test_commands_report_real_sizes_and_paths(tmp_path):
    source, packed = tmp_path / "a.txt", tmp_path / "a.txt.air"
    source.write_bytes(TEXT)
    result = CliRunner().invoke(cli, ["compress", str(source)])
    size = ZstdCompressor().compress(TEXT).compressed_size
    lines = [line.split() for line in result.output.splitlines()]
    assert f"Output          {packed}" in result.output
    assert ["Original", "5,000", "bytes"] in lines
    assert ["Compressed", str(size), "bytes"] in lines
    assert ["Ratio", f"{5000 / size:.2f}x"] in lines
    assert ["Strategy", "traditional_zstd"] in lines

    source.unlink()
    result = CliRunner().invoke(cli, ["decompress", str(packed)])
    assert ["Size", "5,000", "bytes"] in [line.split() for line in result.output.splitlines()]
    assert source.read_bytes() == TEXT
