//! Reads an AIR2 file from front to back.

use std::io::{Read, Write};

use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    base::{BaseId, parse_segments},
    container::{Block, BlockKind, GroupEntry, HEADER_LEN, Header, Kind, check_footer},
    damaged, limits,
    patch_group::PatchHead,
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
    unpack_file(src, header, out, max_output, progress)
}

/// `header` has been read from `src`.
pub fn unpack_file(
    src: &mut dyn Read,
    header: Header,
    out: &mut dyn Write,
    max_output: Option<u64>,
    progress: &mut dyn FnMut(u64, u64) -> Result<()>,
) -> Result<u64> {
    let mut output = Output::new(header, out, max_output, progress)?;
    let mut blocks = BlockReader::new(src, header)?;
    if header.kind == Kind::Patch {
        let (id, _) = parse_segments(&blocks.base()?.decompress()?)?;
        return Err(Error::NeedsBase(id));
    }
    let pool = thread_pool()?;
    let mut rebuilder = Rebuilder::default();

    let footer = loop {
        let position = blocks.position;
        let raw = match blocks.next_group()? {
            Next::Group(raw) => raw,
            Next::Footer(footer) => break footer,
        };
        let group = pool.install(|| Group::from_blocks(&raw))?;
        drop(raw);
        output.start_group(position, &group)?;
        for data in rebuilder.rebuild(&pool, &group)? {
            output.write(&data)?;
        }
        output.report()?;
    };
    output.finish(blocks, &footer)
}

/// Writes the original and keeps what the footer has to agree with.
pub struct Output<'a> {
    out: &'a mut dyn Write,
    progress: &'a mut dyn FnMut(u64, u64) -> Result<()>,
    size: u64,
    done: u64,
    sha256: Sha256,
    groups: Vec<GroupEntry>,
}

impl<'a> Output<'a> {
    pub fn new(
        header: Header,
        out: &'a mut dyn Write,
        max_output: Option<u64>,
        progress: &'a mut dyn FnMut(u64, u64) -> Result<()>,
    ) -> Result<Self> {
        let size = header.original_size;
        if max_output.is_some_and(|max| size > max) {
            return Err(Error::TooLarge {
                original_size: size,
            });
        }
        Ok(Self {
            out,
            progress,
            size,
            done: 0,
            sha256: Sha256::new(),
            groups: Vec::new(),
        })
    }

    /// `position` is where the group starts in the AIR2 file.
    pub fn start_group(&mut self, position: u64, group: &Group) -> Result<()> {
        let mut len = 0u64;
        for op in &group.ops {
            len = len.saturating_add(op.output_len());
        }
        if len > self.size - self.done {
            return damaged("it contains more data than announced");
        }
        let continues = group.ops[0].long_part().is_some_and(Part::continues);
        let entry_point = match self.groups.last() {
            Some(previous) if continues => previous.entry_point,
            _ => self.groups.len() as u64,
        };
        self.groups.push(GroupEntry {
            position,
            output_position: self.done,
            output_len: len,
            entry_point,
        });
        Ok(())
    }

    pub fn write(&mut self, data: &[u8]) -> Result<()> {
        self.sha256.update(data);
        self.out.write_all(data)?;
        self.done += data.len() as u64;
        Ok(())
    }

    pub fn report(&mut self) -> Result<()> {
        (self.progress)(self.done, self.size)
    }

    pub fn finish(self, blocks: BlockReader, footer: &Block) -> Result<u64> {
        if self.done != self.size {
            return damaged("it contains less data than announced");
        }
        let sha256 = self.sha256.finalize().into();
        check_footer(blocks.src, footer, blocks.position, &self.groups, &sha256)?;
        Ok(self.size)
    }
}

/// The base file that is needed to restore this AIR2 file, if it is a patch.
pub fn base_id(src: &mut dyn Read) -> Result<Option<BaseId>> {
    let header = Header::read(src)?;
    match header.kind {
        Kind::File => Ok(None),
        Kind::Patch => {
            let list = BlockReader::new(src, header)?.base()?.decompress()?;
            Ok(Some(parse_segments(&list)?.0))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    pub original_size: u64,
    pub packed_size: u64,
    pub groups: u64,
    /// Original and stored bytes of every lane. In a patch the lanes are compressed
    /// together, so the second number is 0.
    pub lanes: [(u64, u64); LANES],
    /// The base file, if this is a patch.
    pub base: Option<BaseId>,
}

/// Describes an AIR2 file. Checks the hashes of its blocks, but restores nothing.
pub fn info(src: &mut dyn Read) -> Result<Info> {
    let header = Header::read(src)?;
    let mut info = Info {
        original_size: header.original_size,
        packed_size: 0,
        groups: 0,
        lanes: Default::default(),
        base: None,
    };
    let mut blocks = BlockReader::new(src, header)?;
    if header.kind == Kind::Patch {
        info.base = Some(parse_segments(&blocks.base()?.decompress()?)?.0);
    }
    loop {
        match blocks.next_group()? {
            Next::Group(group) => {
                info.groups += 1;
                for block in group {
                    match block.kind {
                        BlockKind::Lane(lane) => {
                            let lane = &mut info.lanes[usize::from(lane)];
                            lane.0 += u64::from(block.original_len);
                            lane.1 += block.data.len() as u64;
                        }
                        BlockKind::PatchGroup => {
                            let (head, _) = PatchHead::read(&block)?;
                            for (lane, len) in info.lanes.iter_mut().zip(head.lane_lens) {
                                lane.0 += len as u64;
                            }
                        }
                        _ => {}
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

pub struct BlockReader<'a> {
    src: &'a mut dyn Read,
    kind: Kind,
    max_content: usize,
    pub position: u64,
    /// The block at `position`, if it has been read already.
    first: Option<Block>,
}

pub enum Next {
    /// Lane blocks, then the recipe. In a patch just one block.
    Group(Vec<Block>),
    Footer(Block),
}

impl<'a> BlockReader<'a> {
    /// Also skips the blocks that are not needed. They are only allowed here.
    pub fn new(src: &'a mut dyn Read, header: Header) -> Result<Self> {
        let mut position = HEADER_LEN as u64;
        let first = loop {
            let block = Block::read(src)?;
            if !matches!(block.kind, BlockKind::Skippable(_)) {
                break block;
            }
            position += block.stored_size();
            if position > (HEADER_LEN + limits::SKIPPABLE) as u64 {
                return damaged("the blocks to skip are too large");
            }
        };
        Ok(Self {
            src,
            kind: header.kind,
            max_content: header.max_content as usize,
            position,
            first: Some(first),
        })
    }

    fn next(&mut self) -> Result<Block> {
        match self.first.take() {
            Some(block) => Ok(block),
            None => Block::read(self.src),
        }
    }

    /// The block of a patch that names the base file.
    pub fn base(&mut self) -> Result<Block> {
        let block = self.next()?;
        if block.kind != BlockKind::Base {
            return damaged("the older version is not named");
        }
        self.position += block.stored_size();
        Ok(block)
    }

    /// Never holds more content than the header allows.
    pub fn next_group(&mut self) -> Result<Next> {
        match self.kind {
            Kind::File => self.next_blocks(),
            Kind::Patch => {
                let block = self.next()?;
                match block.kind {
                    BlockKind::Footer => return Ok(Next::Footer(block)),
                    BlockKind::PatchGroup => {}
                    _ => return damaged("a block that does not belong here"),
                }
                if PatchHead::read(&block)?.0.content_len() > self.max_content {
                    return damaged("a group is too large");
                }
                self.position += block.stored_size();
                Ok(Next::Group(vec![block]))
            }
        }
    }

    fn next_blocks(&mut self) -> Result<Next> {
        let mut blocks: Vec<Block> = Vec::new();
        let mut content = 0;
        // Lane and length of the block before
        let mut last = (0, limits::BLOCK as u32);
        loop {
            let block = self.next()?;
            match block.kind {
                BlockKind::Footer if blocks.is_empty() => return Ok(Next::Footer(block)),
                BlockKind::Footer => return damaged("a group has no recipe"),
                BlockKind::Lane(lane) => {
                    content += block.original_len as usize;
                    if content > self.max_content {
                        return damaged("a group is too large");
                    }
                    // Without this rule, a group could consist of millions of blocks
                    if lane < last.0 || (lane == last.0 && last.1 != limits::BLOCK as u32) {
                        return damaged("blocks are out of order");
                    }
                    last = (lane, block.original_len);
                }
                BlockKind::Recipe => {}
                _ => return damaged("a block that does not belong here"),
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
