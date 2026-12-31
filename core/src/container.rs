//! Header, blocks, footer and trailer.

use std::{
    io::{self, Read, Write},
    ops::RangeInclusive,
};

use twox_hash::XxHash64;

use crate::{Error, Result, damaged, limits, varint};

pub const HEADER_LEN: usize = 32;
const BLOCK_HEADER_LEN: usize = 24;
const MAGIC: &[u8; 4] = b"AIR2";
const END: &[u8; 8] = b"AIR2END\0";
const FORMAT_VERSION: u8 = 1;
const DEFLATE_RECIPE: u8 = 1;
const JPEG_RECIPE: u8 = 1;

/// What the groups of a file need besides the file itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    File = 0,
    /// Only holds the changes to an older version, the base file.
    Patch = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub original_size: u64,
    /// Upper bound for the content of any group.
    pub max_content: u32,
}

impl Header {
    pub fn to_bytes(self) -> [u8; HEADER_LEN] {
        let mut b = [0; HEADER_LEN];
        b[..4].copy_from_slice(MAGIC);
        b[4] = FORMAT_VERSION;
        b[5] = self.kind as u8;
        b[8..16].copy_from_slice(&self.original_size.to_le_bytes());
        b[16..20].copy_from_slice(&self.max_content.to_le_bytes());
        b[20] = DEFLATE_RECIPE;
        b[21] = JPEG_RECIPE;
        let hash = XxHash64::oneshot(0, &b[..24]);
        b[24..].copy_from_slice(&hash.to_le_bytes());
        b
    }

    pub fn read(src: &mut dyn Read) -> Result<Self> {
        let mut b = [0; HEADER_LEN];
        read_exact(src, &mut b)?;
        if &b[..4] != MAGIC {
            return damaged("it is not an AIR2 file");
        }
        if XxHash64::oneshot(0, &b[..24]) != u64_at(&b, 24) {
            return damaged("wrong checksum in the header");
        }
        // From here on the header is intact, so a surprise means a newer format
        let kind = match b[5] {
            0 => Some(Kind::File),
            1 => Some(Kind::Patch),
            _ => None,
        };
        let Some(kind) = kind.filter(|_| {
            b[4] == FORMAT_VERSION
                && b[6..8] == [0; 2]
                && b[20] == DEFLATE_RECIPE
                && b[21] == JPEG_RECIPE
                && b[22..24] == [0; 2]
        }) else {
            return damaged("it was made by a newer version of AirOne");
        };
        let header = Self {
            kind,
            original_size: u64_at(&b, 8),
            max_content: u32_at(&b, 16),
        };
        if header.max_content as usize > limits::CONTENT {
            return damaged("groups are too large");
        }
        Ok(header)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Lane(u8),
    Recipe,
    Footer,
    /// Names the base file of a patch and the parts of it that are used.
    Base,
    /// A whole group of a patch. See `patch_group`.
    PatchGroup,
    /// Not known to this version, and not needed to restore the file.
    Skippable(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Stored = 0,
    Zstd = 1,
}

#[derive(Debug, Clone)]
pub struct Block {
    pub kind: BlockKind,
    pub codec: Codec,
    pub original_len: u32,
    pub data: Vec<u8>,
}

impl Block {
    /// Compresses `data` if that makes it smaller. `data` has 1 byte to 4 MiB.
    pub fn compress(kind: BlockKind, data: &[u8], level: i32) -> Result<Self> {
        let original_len = data.len() as u32;
        let compressed = zstd::bulk::compress(data, level)?;
        let (codec, data) = if compressed.len() < data.len() {
            (Codec::Zstd, compressed)
        } else {
            (Codec::Stored, data.to_vec())
        };
        Ok(Self {
            kind,
            codec,
            original_len,
            data,
        })
    }

    pub fn decompress(&self) -> Result<Vec<u8>> {
        if self.codec == Codec::Stored {
            return Ok(self.data.clone());
        }
        let len = self.original_len as usize;
        match zstd::bulk::decompress(&self.data, len) {
            Ok(data) if data.len() == len && is_plain_frame(&self.data, len, 0..=limits::BLOCK) => {
                Ok(data)
            }
            _ => damaged("a block cannot be decompressed"),
        }
    }

    pub fn stored_size(&self) -> u64 {
        (BLOCK_HEADER_LEN + self.data.len()) as u64
    }

    pub fn write(&self, out: &mut dyn Write) -> io::Result<()> {
        let mut b = [0; BLOCK_HEADER_LEN];
        (b[0], b[1]) = match self.kind {
            BlockKind::Lane(lane) => (1, lane),
            BlockKind::Recipe => (2, 0),
            BlockKind::Footer => (3, 0),
            BlockKind::Base => (4, 0),
            BlockKind::PatchGroup => (5, 0),
            BlockKind::Skippable(kind) => (kind, 0),
        };
        b[2] = self.codec as u8;
        b[4..8].copy_from_slice(&self.original_len.to_le_bytes());
        b[8..12].copy_from_slice(&(self.data.len() as u32).to_le_bytes());
        let hash = block_hash(&b[..16], &self.data);
        b[16..].copy_from_slice(&hash.to_le_bytes());
        out.write_all(&b)?;
        out.write_all(&self.data)
    }

    pub fn read(src: &mut dyn Read) -> Result<Self> {
        let mut b = [0; BLOCK_HEADER_LEN];
        read_exact(src, &mut b)?;
        let kind = match (b[0], b[1]) {
            (1, lane @ 0..=7) => BlockKind::Lane(lane),
            (2, 0) => BlockKind::Recipe,
            (3, 0) => BlockKind::Footer,
            (4, 0) => BlockKind::Base,
            (5, 0) => BlockKind::PatchGroup,
            (kind @ 128.., _) => BlockKind::Skippable(kind),
            _ => return damaged("unknown block"),
        };
        let codec = match b[2] {
            0 => Codec::Stored,
            _ if matches!(kind, BlockKind::Skippable(_)) => Codec::Stored,
            1 if kind != BlockKind::Footer => Codec::Zstd,
            _ => return damaged("unknown codec"),
        };
        let original_len = u32_at(&b, 4);
        let stored_len = u32_at(&b, 8);
        let (original, stored) = (original_len as usize, stored_len as usize);
        let lengths_fit = match (kind, codec) {
            (BlockKind::Skippable(_), _) => stored <= limits::SKIPPABLE,
            (BlockKind::PatchGroup, _) => {
                (1..=limits::PATCH_GROUP).contains(&original)
                    && stored <= original + limits::PATCH_HEAD
            }
            (_, Codec::Stored) => (1..=limits::BLOCK).contains(&original) && stored == original,
            (_, Codec::Zstd) => (1..=limits::BLOCK).contains(&original) && stored < original,
        };
        if !lengths_fit || b[3] != 0 || b[12..16] != [0; 4] {
            return damaged("invalid block header");
        }
        let mut data = vec![0; stored_len as usize];
        read_exact(src, &mut data)?;
        if block_hash(&b[..16], &data) != u64_at(&b, 16) {
            return damaged("wrong checksum in a block");
        }
        Ok(Self {
            kind,
            codec,
            original_len,
            data,
        })
    }
}

/// Whether `data` is exactly one zstd frame for `len` bytes, with a window that every
/// decoder accepts. The library also takes several frames and frames to skip.
pub fn is_plain_frame(data: &[u8], len: usize, windows: RangeInclusive<usize>) -> bool {
    let &[0x28, 0xb5, 0x2f, 0xfd, descriptor, next, ..] = data else {
        return false;
    };
    let single_segment = descriptor & 0x20 != 0;
    let window = if single_segment {
        len as u64
    } else {
        let base = 1u64 << (10 + (next >> 3));
        base + base / 8 * u64::from(next & 7)
    };
    let names_dictionary = descriptor & 3 != 0;
    (*windows.start() as u64..=*windows.end() as u64).contains(&window)
        && !names_dictionary
        && zstd::zstd_safe::find_frame_compressed_size(data) == Ok(data.len())
}

/// Where a group is, for programs that jump to a position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupEntry {
    pub position: u64,
    pub output_position: u64,
    pub output_len: u64,
    /// Number of the group where reading has to start.
    pub entry_point: u64,
}

/// Writes footer and trailer. `position` is where the footer starts.
pub fn write_footer(
    out: &mut dyn Write,
    position: u64,
    groups: &[GroupEntry],
    sha256: &[u8; 32],
) -> Result<()> {
    let data = footer_content(groups, sha256);
    if data.len() > limits::BLOCK {
        return Err(Error::Internal("the file has too many parts".into()));
    }
    Block {
        kind: BlockKind::Footer,
        codec: Codec::Stored,
        original_len: data.len() as u32,
        data,
    }
    .write(out)?;
    out.write_all(&position.to_le_bytes())?;
    out.write_all(END)?;
    Ok(())
}

/// Checks footer and trailer against what was read before them.
pub fn check_footer(
    src: &mut dyn Read,
    footer: &Block,
    position: u64,
    groups: &[GroupEntry],
    sha256: &[u8; 32],
) -> Result<()> {
    let mut trailer = [0; 16];
    read_exact(src, &mut trailer)?;
    if u64_at(&trailer, 0) != position || &trailer[8..] != END {
        return damaged("invalid end of file");
    }
    if src.read(&mut [0])? != 0 {
        return damaged("there is extra data after the end");
    }
    if !footer.data.ends_with(sha256) {
        return damaged("the restored data does not match the original");
    }
    if footer.data != footer_content(groups, sha256) {
        return damaged("the index does not match the content");
    }
    Ok(())
}

fn footer_content(groups: &[GroupEntry], sha256: &[u8; 32]) -> Vec<u8> {
    let mut data = Vec::new();
    varint::put(&mut data, groups.len() as u64);
    for group in groups {
        varint::put(&mut data, group.position);
        varint::put(&mut data, group.output_position);
        varint::put(&mut data, group.output_len);
        varint::put(&mut data, group.entry_point);
    }
    data.extend_from_slice(sha256);
    data
}

fn block_hash(header: &[u8], data: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut hasher = XxHash64::with_seed(0);
    hasher.write(header);
    hasher.write(data);
    hasher.finish()
}

fn read_exact(src: &mut dyn Read, buf: &mut [u8]) -> Result<()> {
    match src.read_exact(buf) {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => damaged("it ends too early"),
        other => Ok(other?),
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
