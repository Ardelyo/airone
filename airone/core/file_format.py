import io
import json
import os
import stat
import struct

from ..compressors.base import CompressionResult
from ..exceptions import FormatError
from .atomic import atomic_write


class AirFileFormat:
    """
    Handles .air container format I/O
    Critical for any compression/decompression
    """
    MAGIC = b'AIR1'
    VERSION = 1
    HEADER_SIZE = 512
    
    @staticmethod
    def write(output_path, result: CompressionResult):
        """Write .air file"""
        with atomic_write(output_path) as f:
            f.write(AirFileFormat._start(result))
            f.write(result.compressed_data)

    @staticmethod
    def encode(result: CompressionResult) -> bytes:
        """The content of the .air file"""
        return AirFileFormat._start(result) + result.compressed_data

    @staticmethod
    def _start(result: CompressionResult) -> bytes:
        """Header and metadata"""
        # For simplicity in Phase 1, we use a basic header format
        # Magic + Version + Original Size + Compressed Size + Metadata Len
        metadata_bytes = json.dumps(result.metadata).encode('utf-8')

        # Pack: 4s H Q Q Q (4 bytes str, 2 bytes unshort, 8 bytes ullong x3)
        # 4 + 2 + 8 + 8 + 8 = 30 bytes
        header = struct.pack('<4sHQQQ', AirFileFormat.MAGIC, AirFileFormat.VERSION,
                             result.original_size, len(result.compressed_data),
                             len(metadata_bytes))
        return header.ljust(AirFileFormat.HEADER_SIZE, b'\0') + metadata_bytes
    
    @staticmethod
    def read(input_path):
        """Read .air file and return basic data"""
        with open(input_path, 'rb') as f:
            status = os.fstat(f.fileno())
            if stat.S_ISREG(status.st_mode):
                return AirFileFormat._parse(f, status.st_size)
            content = f.read()  # a pipe has no size, so read it first
            return AirFileFormat._parse(io.BytesIO(content), len(content))

    @staticmethod
    def _parse(f, size):
        """Read a container of *size* bytes from the binary stream *f*"""
        header = f.read(AirFileFormat.HEADER_SIZE)
        if len(header) < AirFileFormat.HEADER_SIZE:
            raise FormatError("File too small to be a valid .air archive")
        
        magic, version, original_size, comp_size, meta_len = struct.unpack('<4sHQQQ', header[:30])
        
        if magic != AirFileFormat.MAGIC:
            raise FormatError(f"Invalid magic bytes. Expected {AirFileFormat.MAGIC}, got {magic}")
        if version != AirFileFormat.VERSION:
            raise FormatError(f"Unsupported AirOne format version: {version}")
            
        # Checked before reading, so a damaged length cannot exhaust memory
        if AirFileFormat.HEADER_SIZE + meta_len + comp_size > size:
            raise FormatError("The .air file is truncated or damaged")

        metadata_bytes = f.read(meta_len)
        try:
            metadata = json.loads(metadata_bytes.decode('utf-8'))
        except (ValueError, RecursionError) as exc:
            raise FormatError("The .air metadata is damaged") from exc
        if not isinstance(metadata, dict):
            raise FormatError("The .air metadata is damaged")
        
        compressed_data = f.read(comp_size)
        
        return {
            "original_size": original_size,
            "compressed_size": comp_size,
            "metadata": metadata,
            "compressed_data": compressed_data
        }

    @staticmethod
    def validate(file_path):
        """Verify file integrity"""
        # Read header logic wrapped around read function for validation
        try:
            AirFileFormat.read(file_path)
            return True
        except FormatError:
            return False
