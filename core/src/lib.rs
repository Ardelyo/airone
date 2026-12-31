//! AIR2: stores files that contain DEFLATE or JPEG data in a smaller form and
//! restores them bit for bit. The format is described in `docs/format/air2.md`.

#![deny(unsafe_code)]

mod base;
mod container;
mod diff;
mod emit;
mod jpeg;
mod long;
mod pack;
mod pack_patch;
mod patch_group;
mod plan;
#[cfg(feature = "python")]
mod python;
mod rebuild;
mod recipe;
mod scan;
mod similar;
mod unpack;
mod unpack_patch;
mod unwrap;
mod varint;

use std::{fmt, io};

pub use base::{Base, BaseId};
pub use pack::{Mode, Summary, pack};
pub use pack_patch::pack_patch;
pub use scan::is_supported;
pub use unpack::{Info, base_id, info, unpack};
pub use unpack_patch::unpack_patch;

/// Internals for tests that build damaged files on purpose. Not a stable interface.
#[doc(hidden)]
pub mod testing {
    pub use crate::base::{Segment, Step, Windows, encode_segments, parse_segments};
    pub use crate::container::{Block, BlockKind, Codec, GroupEntry, Header, Kind, write_footer};
    pub use crate::patch_group::{PatchHead, encode_group};
    pub use crate::rebuild::Group;
    pub use crate::recipe::{Content, Deflate, Op, Part, encode};
}

/// Limits that are part of the format.
pub mod limits {
    const MIB: usize = 1 << 20;

    pub const BLOCK: usize = 4 * MIB;
    /// All lanes of a group together.
    pub const CONTENT: usize = 32 * MIB;
    /// Output of a group plus the content of every nested stream.
    pub const BUILT: usize = 64 * MIB;
    /// DEFLATE, PNG and JPEG operations in a group.
    pub const STREAMS: usize = 1 << 16;
    /// All operations in a group. `STREAMS` streams never need more without ADD: every
    /// list of operations has at most one copy more than it has streams.
    pub const OPERATIONS: usize = 1 << 18;
    pub const DEPTH: usize = 4;
    pub const JPEG_MEMORY: u64 = 192 * MIB as u64;
    /// Coefficient memory of all JPEG operations in a group. Bounds the blocks that a
    /// group makes the reader decode, whatever the images claim to be.
    pub const JPEG_MEMORY_SUM: u64 = 512 * MIB as u64;
    /// Blocks times scans per unit of coefficient memory: 32 scans of a progressive image.
    pub const JPEG_WORK_PER_UNIT: u64 = 8192;
    /// Pixels per byte of a JPEG. An empty progressive image has close to 512.
    pub const JPEG_PIXELS: u64 = 512;
    /// Blocks times scans of a progressive JPEG, per byte.
    pub const JPEG_WORK: u64 = 96;

    /// Blocks that a reader skips, with their headers.
    pub const SKIPPABLE: usize = 1 << 16;
    /// Content and recipe of a patch group.
    pub const PATCH_GROUP: usize = CONTENT + BLOCK;
    /// Bytes that a patch group may be longer than its content and recipe.
    pub const PATCH_HEAD: usize = 128;
    /// zstd window of a patch group.
    pub const PATCH_FRAME: usize = 128 * MIB;
    /// Parts of the base file that one group sees.
    pub const WINDOW: usize = 64 * MIB;
    pub const SEGMENTS: usize = 1 << 16;
    /// Content of all streams around the one that a segment is in.
    pub const PARENTS: usize = 64 * MIB;

    /// Work for reading a base file of `size` bytes. The units are bytes.
    pub fn base_work(size: u64) -> u64 {
        size.saturating_mul(64).saturating_add(256 * MIB as u64)
    }

    /// Work for every DEFLATE block and every IDAT chunk. Empty ones take time, too.
    pub const WORK_PER_BLOCK: u64 = 1024;

    /// Bytes that all COPY operations of a patch may take from its base file.
    pub fn copied_bytes(size: u64) -> u64 {
        size.saturating_mul(16)
    }

    /// Content of all streams in a file, for writing a patch.
    pub const PATCH_CONTENT: usize = 2 << 30;
    /// Size of both files, for writing a patch.
    pub const PATCH_FILE: usize = 512 * MIB;

    /// COPY operations in a patch.
    pub fn copies(size: u64) -> u64 {
        size / 16 + OPERATIONS as u64
    }
}

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    /// The AIR2 data is damaged or breaks a rule of the format.
    Damaged(String),
    /// The original is larger than the caller allows.
    TooLarge {
        original_size: u64,
    },
    /// The file is a patch and can only be restored with this base file.
    NeedsBase(BaseId),
    /// The file is a patch for another base file, namely this one.
    WrongBase(BaseId),
    /// The source did not have the announced size.
    SourceChanged,
    /// A bug in this library: data it wrote could not be read back.
    Internal(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => error.fmt(f),
            Error::Damaged(what) => write!(f, "The .air file is damaged: {what}"),
            Error::TooLarge { original_size } => write!(
                f,
                "The original file has {original_size} bytes, more than allowed"
            ),
            Error::NeedsBase(id) => write!(
                f,
                "This .air file only holds changes. It needs the older version with {id}"
            ),
            Error::WrongBase(id) => write!(
                f,
                "This is not the older version that the .air file was made from. It needs the one with {id}"
            ),
            Error::SourceChanged => f.write_str("The file changed while it was being read"),
            Error::Internal(what) => write!(f, "Internal error, nothing was written: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Error::Io(error)
    }
}

fn damaged<T>(what: impl Into<String>) -> Result<T> {
    Err(Error::Damaged(what.into()))
}

/// Runs code of the vendored libraries, which panics on some invalid data.
fn catch_panic<T>(f: impl FnOnce() -> Option<T>) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .ok()
        .flatten()
}
