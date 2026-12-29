//! AIR2: stores files that contain DEFLATE or JPEG data in a smaller form and
//! restores them bit for bit. The format is described in `docs/format/air2.md`.

#![deny(unsafe_code)]

mod container;
mod emit;
mod jpeg;
mod pack;
mod plan;
#[cfg(feature = "python")]
mod python;
mod rebuild;
mod recipe;
mod scan;
mod unpack;
mod unwrap;
mod varint;

use std::{fmt, io};

pub use pack::{Mode, Summary, pack};
pub use scan::is_supported;
pub use unpack::{Info, info, unpack};

/// Internals for tests that build damaged files on purpose. Not a stable interface.
#[doc(hidden)]
pub mod testing {
    pub use crate::container::{Block, BlockKind, Codec, GroupEntry, Header, write_footer};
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
    /// All operations in a group. `STREAMS` streams never need more: every list of
    /// operations has at most one copy more than it has streams.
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
