//! Builds the files that the tests pack.
#![allow(dead_code)]

use std::io::Write;

use airone_core::{
    Base, BaseId, Info, Mode, info, pack, pack_patch,
    testing::{
        Block, BlockKind, Codec, Content, Group, GroupEntry, Header, Kind, Op, Segment, Step,
        Windows, encode_group, encode_segments, write_footer,
    },
    unpack, unpack_patch,
};
use flate2::{Compression, write::DeflateEncoder};
use sha2::{Digest, Sha256};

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

pub fn id(base: &[u8]) -> BaseId {
    BaseId {
        size: base.len() as u64,
        sha256: Sha256::digest(base).into(),
    }
}

pub fn bytes(from: u64, len: u64) -> Segment {
    Segment {
        path: Vec::new(),
        from,
        len,
    }
}

pub fn step(at: usize, len: usize) -> Step {
    Step {
        at: at as u64,
        len: len as u64,
        png: false,
    }
}

pub fn part(path: &[Step], from: u64, len: u64) -> Segment {
    Segment {
        path: path.to_vec(),
        from,
        len,
    }
}

/// Where `part` starts in `data`.
pub fn find(data: &[u8], part: &[u8]) -> usize {
    data.windows(part.len()).position(|w| w == part).unwrap()
}

/// A patch that tests write by hand. What they change afterwards gets valid hashes.
#[derive(Clone)]
pub struct Patch {
    pub header: Header,
    pub list: Vec<u8>,
    pub groups: Vec<Block>,
    pub output_lens: Vec<u64>,
    /// Every group is one if this is empty.
    pub entry_points: Vec<u64>,
    pub sha256: [u8; 32],
}

/// The segments of its window, its lanes, and its recipe.
pub type HandMade<'a> = (std::ops::Range<usize>, &'a [(u8, &'a [u8])], Vec<Op>);

impl Patch {
    pub fn new(base: &[u8], new: &[u8], segments: &[Segment], groups: &[HandMade]) -> Self {
        let mut source = base;
        let mut windows = Windows::new(&mut source, segments.to_vec());
        let blocks = groups.iter().map(|(range, lanes, ops)| {
            let mut group = Group::default();
            group.ops.clone_from(ops);
            for (lane, data) in *lanes {
                group.lanes[usize::from(*lane)] = data.to_vec();
            }
            let window = windows.get(range.clone(), &mut || Ok(())).unwrap();
            encode_group(&group, range.clone(), window, 9).unwrap()
        });
        Self {
            groups: blocks.collect(),
            header: Header {
                kind: Kind::Patch,
                original_size: new.len() as u64,
                max_content: 32 << 20,
            },
            list: encode_segments(&id(base), segments),
            output_lens: groups
                .iter()
                .map(|(_, _, ops)| ops.iter().map(Op::output_len).sum())
                .collect(),
            entry_points: Vec::new(),
            sha256: Sha256::digest(new).into(),
        }
    }

    pub fn write(&self) -> Vec<u8> {
        self.write_with(&[])
    }

    /// `extra` comes directly after the header.
    pub fn write_with(&self, extra: &[Block]) -> Vec<u8> {
        let mut out = self.header.to_bytes().to_vec();
        extra.iter().for_each(|b| b.write(&mut out).unwrap());
        if !self.list.is_empty() {
            let list = Block::compress(BlockKind::Base, &self.list, 1).unwrap();
            list.write(&mut out).unwrap();
        }
        let mut entries: Vec<GroupEntry> = Vec::new();
        let mut output_position = 0;
        for (i, block) in self.groups.iter().enumerate() {
            let output_len = self.output_lens[i];
            entries.push(GroupEntry {
                position: out.len() as u64,
                output_position,
                output_len,
                entry_point: *self.entry_points.get(i).unwrap_or(&(i as u64)),
            });
            output_position += output_len;
            block.write(&mut out).unwrap();
        }
        let position = out.len() as u64;
        write_footer(&mut out, position, &entries, &self.sha256).unwrap();
        out
    }
}

pub fn skippable(kind: u8, len: usize) -> Block {
    Block {
        kind: BlockKind::Skippable(kind),
        codec: Codec::Stored,
        original_len: 0,
        data: vec![7; len],
    }
}

pub fn try_apply(patch: &[u8], base: &[u8]) -> airone_core::Result<Vec<u8>> {
    let mut restored = Vec::new();
    apply_to(patch, &mut { base }, &mut restored)?;
    Ok(restored)
}

pub fn apply_to(patch: &[u8], base: &mut dyn Base, out: &mut Vec<u8>) -> airone_core::Result<u64> {
    unpack_patch(&mut { patch }, base, out, None, &mut |_, _| Ok(()))
}

/// Two versions of a file. Their patch has every kind of operation, and segments on
/// several levels.
pub fn all_kinds() -> (Vec<u8>, Vec<u8>) {
    let mut random = Random(41);
    let text = random.text(12_000);
    let table = random.bytes(6000);
    let image = png(60, 40, 300);
    let version = |text: &[u8], table: &[u8], extra: &[u8]| {
        let inner = zip(&[("c.xml", text), ("d.png", &image), ("e.bin", table)]);
        zip(&[
            ("a.xml", &[extra, text].concat()),
            ("b.zip", &inner),
            ("noise.bin", &Random(42).bytes(3000)),
            ("f.bin", extra),
        ])
    };
    let mut new_table = table.clone();
    for byte in new_table.iter_mut().step_by(30) {
        *byte = byte.wrapping_add(3);
    }
    let new_text = [&text[..5000], b"something new", &text[5100..]].concat();
    let base = version(&text, &table, b"old");
    let extra = [JPEG, &png(50, 30, 200)].concat();
    (base, version(&new_text, &new_table, &extra))
}

/// The number of the operation, for tests that need all of them.
pub fn codes(ops: &[Op]) -> std::collections::BTreeSet<u8> {
    let mut found = std::collections::BTreeSet::new();
    for op in ops {
        let (code, stream) = match op {
            Op::Raw { .. } => (1, None),
            Op::Deflate(d) => (2, Some(d)),
            Op::Png { stream, .. } => (3, Some(stream)),
            Op::Jpeg { .. } => (4, None),
            Op::Copy { .. } => (5, None),
            Op::Add { .. } => (6, None),
        };
        found.insert(code);
        if let Some(Content::Nested(ops)) = stream.map(|d| &d.content) {
            found.extend(codes(ops));
        }
    }
    found
}

/// Makes a patch and tries it. `None` means that a patch is not possible.
pub fn try_diff(base: &[u8], new: &[u8], mode: Mode) -> Option<Vec<u8>> {
    let mut patch = Vec::new();
    let mut last = 0;
    let summary = pack_patch(base, new, &mut patch, mode, &mut |done| {
        assert!(last <= done);
        last = done;
        Ok(())
    })
    .unwrap();
    match summary {
        None => {
            assert!(patch.is_empty());
            None
        }
        Some(summary) => {
            assert_eq!(summary.original_size, new.len() as u64);
            assert_eq!(summary.packed_size, patch.len() as u64);
            assert_eq!(last, new.len() as u64);
            info(&mut &patch[..]).unwrap();
            assert!(try_apply(&patch, base).unwrap() == new);
            Some(patch)
        }
    }
}
