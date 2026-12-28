from click.testing import CliRunner
from airone.cli.main import cli
import os

def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ['--help'])
    assert result.exit_code == 0
    assert 'AirOne: Intelligent Semantic Compression Platform.' in result.output

def test_compress_decompress(tmp_path):
    runner = CliRunner()
    
    # Create test file
    test_file = tmp_path / "test.txt"
    test_file.write_text("Hello World" * 100)
    
    # Compress
    result = runner.invoke(cli, ['compress', str(test_file)])
    assert result.exit_code == 0
    assert 'Compression Complete' in result.output
    
    compressed_file = str(test_file) + '.air'
    assert os.path.exists(compressed_file)
    
    # Decompress
    out_file = tmp_path / "out.txt"
    result = runner.invoke(cli, ['decompress', compressed_file, '-o', str(out_file)])
    assert result.exit_code == 0
    assert 'Decompression Complete' in result.output
    
    assert out_file.read_text() == "Hello World" * 100


def _old_air_file(path, data):
    """An .air file as written before checksums were stored."""
    import json
    import struct

    from airone.compressors.traditional.zstd import ZstdCompressor

    result = ZstdCompressor().compress(data)
    metadata = json.dumps(result.metadata).encode()
    header = struct.pack("<4sHQQQ", b"AIR1", 1, len(data), result.compressed_size, len(metadata))
    path.write_bytes(header.ljust(512, b"\0") + metadata + result.compressed_data)


def test_decompress_shows_warning_for_old_files_every_time(tmp_path):
    for name in ("one", "two"):
        _old_air_file(tmp_path / f"{name}.air", b"data" * 50)
        result = CliRunner().invoke(cli, ["decompress", str(tmp_path / f"{name}.air")])
        assert result.exit_code == 0
        assert "cannot be verified" in result.output
        assert (tmp_path / name).read_bytes() == b"data" * 50


def test_decompress_is_quiet_for_new_files(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"data" * 50)
    CliRunner().invoke(cli, ["compress", str(tmp_path / "a.txt")])
    result = CliRunner().invoke(cli, ["decompress", str(tmp_path / "a.txt.air")])
    assert result.exit_code == 0
    assert "Warning" not in result.output


def test_decompress_damaged_file_fails_and_keeps_existing_output(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"data" * 50)
    CliRunner().invoke(cli, ["compress", str(tmp_path / "a.txt")])
    air = tmp_path / "a.txt.air"
    air.write_bytes(air.read_bytes()[:-3])
    result = CliRunner().invoke(cli, ["decompress", str(air)])
    assert result.exit_code != 0
    assert "damaged" in result.output
    assert (tmp_path / "a.txt").read_bytes() == b"data" * 50


def test_call_with_notices_passes_other_warnings_on():
    import warnings

    import pytest

    from airone.core.notices import call_with_notices
    from airone.exceptions import IntegrityWarning

    def work(value):
        warnings.warn("note", IntegrityWarning)
        warnings.warn("unrelated", DeprecationWarning)
        return value

    with pytest.warns(DeprecationWarning, match="unrelated"):
        assert call_with_notices(work, 5) == (5, ["note"])
