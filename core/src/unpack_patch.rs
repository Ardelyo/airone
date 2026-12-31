//! Restores a file from a patch and its base file.

use std::io::{Read, Write};

use crate::{
    Result,
    base::{Base, Windows, check, parse_segments},
    container::{Header, Kind},
    damaged, limits,
    patch_group::PatchHead,
    rebuild::{Rebuilder, thread_pool},
    recipe::Op,
    unpack::{BlockReader, Next, Output, unpack_file},
};

/// COPY operations move this many bytes at a time.
const PIECE: u64 = 1 << 20;

/// Like `unpack`, but also restores patches. `base` is not used for other files.
pub fn unpack_patch(
    src: &mut dyn Read,
    base: &mut dyn Base,
    out: &mut dyn Write,
    max_output: Option<u64>,
    progress: &mut dyn FnMut(u64, u64) -> Result<()>,
) -> Result<u64> {
    let header = Header::read(src)?;
    if header.kind == Kind::File {
        return unpack_file(src, header, out, max_output, progress);
    }
    let mut output = Output::new(header, out, max_output, progress)?;
    let mut blocks = BlockReader::new(src, header)?;
    let (id, segments) = parse_segments(&blocks.base()?.decompress()?)?;
    check(base, &id)?;

    let mut windows = Windows::new(base, segments);
    let mut copies = Copies::new(id.size);
    let pool = thread_pool()?;
    let mut rebuilder = Rebuilder::default();
    let mut buf = Vec::new();

    let footer = loop {
        let position = blocks.position;
        let block = match blocks.next_group()? {
            Next::Group(mut blocks) => blocks.remove(0),
            Next::Footer(footer) => break footer,
        };
        let (head, data) = PatchHead::read(&block)?;
        let window = windows.get(head.segments.clone(), &mut || output.report())?;
        let group = head.decode(block.codec, data, window, id.size)?;
        drop(block);
        copies.take(&group.ops)?;
        output.start_group(position, &group)?;

        let built = rebuilder.rebuild(&pool, &group)?;
        for (op, data) in group.ops.iter().zip(&built) {
            let &Op::Copy { mut from, len } = op else {
                output.write(data)?;
                continue;
            };
            let end = from + len;
            while from < end {
                buf.resize(PIECE.min(end - from) as usize, 0);
                windows.base().read_at(&mut buf, from)?;
                output.write(&buf)?;
                output.report()?;
                from += buf.len() as u64;
            }
        }
        output.report()?;
    };
    output.finish(blocks, &footer)
}

/// What the COPY operations of a patch may still use.
pub struct Copies {
    count: u64,
    bytes: u64,
}

impl Copies {
    pub fn new(base_len: u64) -> Self {
        Self {
            count: limits::copies(base_len),
            bytes: limits::copied_bytes(base_len),
        }
    }

    pub fn take(&mut self, ops: &[Op]) -> Result<()> {
        for op in ops {
            if let Op::Copy { len, .. } = op {
                match (self.count.checked_sub(1), self.bytes.checked_sub(*len)) {
                    (Some(count), Some(bytes)) => (self.count, self.bytes) = (count, bytes),
                    _ => return damaged("it copies too much from the older version"),
                }
            }
        }
        Ok(())
    }
}
