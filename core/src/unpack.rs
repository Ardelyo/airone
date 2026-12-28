//! Reads an AIR2 file from front to back.

use std::io::{Read, Write};

use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    container::{Block, BlockKind, GroupEntry, HEADER_LEN, Header, check_footer},
    damaged, limits,
    rebuild::{Group, Rebuilder, thread_pool},
    recipe::{LANES, Part},
};

/// Restores the original file and returns its size. On an error, what was already
/// written to `out` must be thrown away: the last check comes after the last byte.
///
/// `progress` is called with the number of bytes written and the original size.
pub fn unpack(
    src: &mut dyn Read,
    out: &mut dyn Write,
    max_output: Option<u64>,
    progress: &mut dyn FnMut(u64, u64) -> Result<()>,
) -> Result<u64> {
    let header = Header::read(src)?;
    let size = header.original_size;
    if max_output.is_some_and(|max| size > max) {
        return Err(Error::TooLarge {
            original_size: size,
        });
    }
    let mut blocks = BlockReader::new(src, header);
    let pool = thread_pool()?;
    let mut rebuilder = Rebuilder::default();
    let mut sha256 = Sha256::new();
    let mut groups: Vec<GroupEntry> = Vec::new();
    let mut done = 0u64;

    let footer = loop {
        let position = blocks.position;
        let raw = match blocks.next_group()? {
            Next::Group(raw) => raw,
            Next::Footer(footer) => break footer,
        };
        let group = pool.install(|| Group::from_blocks(&raw))?;
        drop(raw);
        let len = group.ops.iter().map(|op| op.output_len() as u64).sum();
        if len > size - done {
            return damaged("it contains more data than announced");
        }
        for output in rebuilder.run(&pool, &group) {
            let output = output?;
            sha256.update(&output);
            out.write_all(&output)?;
        }
        let continues = group.ops[0].long_part().is_some_and(Part::continues);
        let entry_point = match groups.last() {
            Some(previous) if continues => previous.entry_point,
            _ => groups.len() as u64,
        };
        groups.push(GroupEntry {
            position,
            output_position: done,
            output_len: len,
            entry_point,
        });
        done += len;
        progress(done, size)?;
    };
    if done != size {
        return damaged("it contains less data than announced");
    }
    let position = blocks.position;
    check_footer(src, &footer, position, &groups, &sha256.finalize().into())?;
    Ok(size)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    pub original_size: u64,
    pub packed_size: u64,
    pub groups: u64,
    /// Original and stored bytes of every lane.
    pub lanes: [(u64, u64); LANES],
}

/// Describes an AIR2 file. Checks the hashes of its blocks, but restores nothing.
pub fn info(src: &mut dyn Read) -> Result<Info> {
    let header = Header::read(src)?;
    let mut info = Info {
        original_size: header.original_size,
        packed_size: 0,
        groups: 0,
        lanes: Default::default(),
    };
    let mut blocks = BlockReader::new(src, header);
    loop {
        match blocks.next_group()? {
            Next::Group(group) => {
                info.groups += 1;
                for block in group {
                    if let BlockKind::Lane(lane) = block.kind {
                        let lane = &mut info.lanes[usize::from(lane)];
                        lane.0 += u64::from(block.original_len);
                        lane.1 += block.data.len() as u64;
                    }
                }
            }
            Next::Footer(footer) => {
                info.packed_size = blocks.position + footer.stored_size() + 16;
                return Ok(info);
            }
        }
    }
}

struct BlockReader<'a> {
    src: &'a mut dyn Read,
    max_content: usize,
    position: u64,
}

enum Next {
    /// Lane blocks, then the recipe.
    Group(Vec<Block>),
    Footer(Block),
}

impl<'a> BlockReader<'a> {
    fn new(src: &'a mut dyn Read, header: Header) -> Self {
        Self {
            src,
            max_content: header.max_content as usize,
            position: HEADER_LEN as u64,
        }
    }

    /// Never holds more content than the header allows.
    fn next_group(&mut self) -> Result<Next> {
        let mut blocks: Vec<Block> = Vec::new();
        let mut content = 0;
        // Lane and length of the block before
        let mut last = (0, limits::BLOCK as u32);
        loop {
            let block = Block::read(self.src)?;
            match block.kind {
                BlockKind::Footer if blocks.is_empty() => return Ok(Next::Footer(block)),
                BlockKind::Footer => return damaged("a group has no recipe"),
                BlockKind::Lane(lane) => {
                    content += block.original_len as usize;
                    if content > self.max_content.min(limits::CONTENT) {
                        return damaged("a group is too large");
                    }
                    // Without this rule, a group could consist of millions of blocks
                    if lane < last.0 || (lane == last.0 && last.1 != limits::BLOCK as u32) {
                        return damaged("blocks are out of order");
                    }
                    last = (lane, block.original_len);
                }
                BlockKind::Recipe => {}
            }
            self.position += block.stored_size();
            let is_recipe = block.kind == BlockKind::Recipe;
            blocks.push(block);
            if is_recipe {
                return Ok(Next::Group(blocks));
            }
        }
    }
}
