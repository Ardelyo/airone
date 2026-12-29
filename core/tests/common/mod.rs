//! Builds the files that the tests pack.
#![allow(dead_code)]

use std::io::Write;

use airone_core::{Info, Mode, info, pack, unpack};
use flate2::{Compression, write::DeflateEncoder};

pub const JPEG: &[u8] = include_bytes!("../data/baseline.jpg");
pub const PROGRESSIVE_JPEG: &[u8] = include_bytes!("../data/progressive.jpg");

pub fn try_pack(data: &[u8], mode: Mode) -> airone_core::Result<Vec<u8>> {
    let mut packed = Vec::new();
    let summary = pack(
        &mut &data[..],
        data.len() as u64,
        &mut packed,
        mode,
        &mut |_| Ok(()),
    )?;
    assert_eq!(summary.original_size, data.len() as u64);
    assert_eq!(summary.packed_size, packed.len() as u64);
    Ok(packed)
}

pub fn try_unpack(packed: &[u8]) -> airone_core::Result<Vec<u8>> {
    let mut restored = Vec::new();
    unpack(&mut &packed[..], &mut restored, None, &mut |_, _| Ok(()))?;
    Ok(restored)
}

/// Packs and restores `data`. Returns the packed file and its description.
pub fn round_trip(data: &[u8]) -> (Vec<u8>, Info) {
    let packed = try_pack(data, Mode::Standard).unwrap();
    let restored = try_unpack(&packed).unwrap();
    assert!(restored == data, "the restored file differs");
    let info = info(&mut &packed[..]).unwrap();
    assert_eq!(info.original_size, data.len() as u64);
    assert_eq!(info.packed_size, packed.len() as u64);
    (packed, info)
}

pub const MIB: usize = 1 << 20;

/// Four DEFLATE blocks with fixed codes and nothing in them.
pub const EMPTY_BLOCKS: &[u8] = &[2, 8, 0x20, 0x80, 0];

/// A small generator, so that tests always see the same data.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() >> 16) as usize % limit
    }

    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next() >> 24) as u8).collect()
    }

    /// Sentences that repeat, often further apart than DEFLATE can see.
    pub fn text(&mut self, len: usize) -> Vec<u8> {
        let sentences: Vec<_> = (0..2000)
            .map(|_| format!("{:x} besar, {:x} kecil.\n", self.next(), self.next()))
            .collect();
        let mut text = Vec::with_capacity(len + 64);
        while text.len() < len {
            text.extend_from_slice(sentences[self.below(2000)].as_bytes());
        }
        text.truncate(len);
        text
    }
}

pub fn deflate(data: &[u8]) -> Vec<u8> {
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::new(6));
    encoder.write_all(data).unwrap();
    encoder.finish().unwrap()
}

pub fn zlib(data: &[u8]) -> Vec<u8> {
    let adler = adler2::adler32_slice(data).to_be_bytes();
    [&b"\x78\x9c"[..], &deflate(data), &adler].concat()
}

pub fn gzip(data: &[u8]) -> Vec<u8> {
    let crc = crc32fast::hash(data).to_le_bytes();
    let len = (data.len() as u32).to_le_bytes();
    let header = b"\x1f\x8b\x08\x08\0\0\0\0\0\x03name.txt\0";
    [&header[..], &deflate(data), &crc, &len].concat()
}

/// A ZIP file whose members are compressed.
pub fn zip(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut directory = Vec::new();
    for (name, data) in members {
        let position = out.len() as u32;
        let compressed = deflate(data);
        let mut fields = vec![20, 0, 0, 0, 8, 0, 0, 0, 0x21, 0x5c];
        fields.extend(crc32fast::hash(data).to_le_bytes());
        fields.extend((compressed.len() as u32).to_le_bytes());
        fields.extend((data.len() as u32).to_le_bytes());
        fields.extend((name.len() as u16).to_le_bytes());
        fields.extend([0, 0]);
        out.extend(b"PK\x03\x04");
        out.extend(&fields);
        out.extend(name.as_bytes());
        out.extend(&compressed);
        directory.extend(b"PK\x01\x02\x14\0");
        directory.extend(&fields);
        directory.extend([0; 10]);
        directory.extend(position.to_le_bytes());
        directory.extend(name.as_bytes());
    }
    let position = out.len() as u32;
    out.extend(&directory);
    out.extend(b"PK\x05\x06\0\0\0\0");
    out.extend((members.len() as u16).to_le_bytes());
    out.extend((members.len() as u16).to_le_bytes());
    out.extend((directory.len() as u32).to_le_bytes());
    out.extend(position.to_le_bytes());
    out.extend([0, 0]);
    out
}

pub fn pdf(streams: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    for (i, stream) in streams.iter().enumerate() {
        write!(
            out,
            "{} 0 obj\n<</Length {}>>\nstream\r\n",
            i + 1,
            stream.len()
        )
        .unwrap();
        out.extend(stream);
        out.extend(b"\nendstream\nendobj\n");
    }
    out.extend(b"%%EOF\n");
    out
}

pub fn png(width: u32, height: u32, chunk_len: usize) -> Vec<u8> {
    let mut rows = Vec::new();
    for y in 0..height {
        rows.push(1);
        rows.extend((0..width * 3).map(|x| ((x * x + y * y) / 97 % 23) as u8));
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], data: &[u8]| {
        let body = [kind, data].concat();
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(&body);
        out.extend(crc32fast::hash(&body).to_be_bytes());
    };
    let size = [width.to_be_bytes(), height.to_be_bytes()].concat();
    chunk(b"IHDR", &[&size[..], &[8, 2, 0, 0, 0]].concat());
    zlib(&rows)
        .chunks(chunk_len)
        .for_each(|data| chunk(b"IDAT", data));
    chunk(b"IEND", b"");
    out
}
