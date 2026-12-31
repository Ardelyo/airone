//! Reads the parts of a base file that a patch refers to.
//!
//! A patch names them by their place in the raw file: bytes, or the content of a
//! DEFLATE stream that starts at some position. That is the same for every program,
//! however it would take the base file apart itself.

use std::{fmt, io, ops::Range};

use miniz_oxide::inflate::{
    TINFLStatus,
    core::{DecompressorOxide, decompress, inflate_flags},
};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result, damaged, limits,
    varint::{get, get_len, get_signed, put, put_signed},
};

/// A file that can be read at any position.
pub trait Base {
    fn size(&self) -> u64;
    /// Fills `buf` with the bytes at position `at`. They are inside of the file.
    fn read_at(&mut self, buf: &mut [u8], at: u64) -> io::Result<()>;
}

impl Base for &[u8] {
    fn size(&self) -> u64 {
        self.len() as u64
    }

    fn read_at(&mut self, buf: &mut [u8], at: u64) -> io::Result<()> {
        let at = at as usize;
        buf.copy_from_slice(&self[at..at + buf.len()]);
        Ok(())
    }
}

/// What a patch says about its base file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseId {
    pub size: u64,
    pub sha256: [u8; 32],
}

impl fmt::Display for BaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bytes and SHA-256 ", self.size)?;
        self.sha256.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// Reads the whole base file and fails if it is another one.
pub fn check(base: &mut dyn Base, id: &BaseId) -> Result<()> {
    if base.size() != id.size {
        return Err(Error::WrongBase(*id));
    }
    let mut sha256 = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    let mut at = 0;
    while at < id.size {
        let len = (buf.len() as u64).min(id.size - at) as usize;
        base.read_at(&mut buf[..len], at)?;
        sha256.update(&buf[..len]);
        at += len as u64;
    }
    if sha256.finalize()[..] != id.sha256 {
        return Err(Error::WrongBase(*id));
    }
    Ok(())
}

/// A DEFLATE stream. `at` is its place in the file, or in the content of the stream
/// around it. A PNG stream is a row of whole IDAT chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Step {
    pub at: u64,
    pub len: u64,
    pub png: bool,
}

impl Step {
    fn end(self) -> u64 {
        self.at + self.len
    }
}

/// `len` bytes at position `from` of the content that `path` leads to, or of the file
/// itself if `path` is empty.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Segment {
    pub path: Vec<Step>,
    pub from: u64,
    pub len: u64,
}

pub fn encode_segments(id: &BaseId, segments: &[Segment]) -> Vec<u8> {
    let mut out = id.size.to_le_bytes().to_vec();
    out.extend_from_slice(&id.sha256);
    put(&mut out, segments.len() as u64);
    // Where the last range ended: in the file, and at every depth
    let mut last = [0u64; 1 + limits::DEPTH];
    for segment in segments {
        put(&mut out, segment.path.len() as u64);
        for (step, last) in segment.path.iter().zip(&mut last[1..]) {
            put_signed(&mut out, step.at.wrapping_sub(*last) as i64);
            put(&mut out, step.len << 1 | u64::from(step.png));
            *last = step.at.wrapping_add(step.len);
        }
        if segment.path.is_empty() {
            put_signed(&mut out, segment.from.wrapping_sub(last[0]) as i64);
            last[0] = segment.from.wrapping_add(segment.len);
        } else {
            put(&mut out, segment.from);
        }
        put(&mut out, segment.len);
    }
    out
}

/// Reads the base block, and checks all that can be known without the base file.
pub fn parse_segments(data: &[u8]) -> Result<(BaseId, Vec<Segment>)> {
    let Some((id, mut data)) = data.split_at_checked(40) else {
        return damaged("the list of parts is too short");
    };
    let id = BaseId {
        size: u64::from_le_bytes(id[..8].try_into().unwrap()),
        sha256: id[8..].try_into().unwrap(),
    };
    if id.size == 0 {
        return damaged("the older version is empty");
    }
    let outside = || damaged("a part is outside of the older version");
    let range = |last: u64, by: i64, len: u64, limit: u64| {
        let at = last.checked_add_signed(by)?;
        let end = at.checked_add(len)?;
        (len > 0 && end <= limit).then_some((at, end))
    };

    let count = get_len(&mut data)?;
    if count > limits::SEGMENTS {
        return damaged("too many parts of the older version");
    }
    let mut segments = Vec::new();
    let mut last = [0u64; 1 + limits::DEPTH];
    for _ in 0..count {
        let depth = get_len(&mut data)?;
        if depth > limits::DEPTH {
            return damaged("a part is nested too deeply");
        }
        let mut path = Vec::with_capacity(depth);
        for (i, last) in last[1..=depth].iter_mut().enumerate() {
            let by = get_signed(&mut data)?;
            let len = get(&mut data)?;
            let (len, png) = (len >> 1, len & 1 != 0);
            let limit = if i == 0 {
                id.size
            } else {
                limits::PARENTS as u64
            };
            let Some((at, end)) = range(*last, by, len, limit) else {
                return outside();
            };
            path.push(Step { at, len, png });
            *last = end;
        }
        let from = if depth == 0 {
            let by = get_signed(&mut data)?;
            last[0].checked_add_signed(by)
        } else {
            Some(get(&mut data)?)
        };
        let len = get(&mut data)?;
        let limit = if depth == 0 { id.size } else { u64::MAX };
        let Some((from, end)) = from.and_then(|from| range(from, 0, len, limit)) else {
            return outside();
        };
        if len > limits::WINDOW as u64 {
            return damaged("a part of the older version is too long");
        }
        if depth == 0 {
            last[0] = end;
        }
        segments.push(Segment { path, from, len });
    }
    if !data.is_empty() {
        return damaged("extra data after the list of parts");
    }
    Ok((id, segments))
}

/// Counts what reading the base file costs, in the way that the format defines.
struct Work<'a> {
    used: &'a mut u64,
    limit: u64,
    /// Is called from time to time, and can stop the work.
    check: &'a mut dyn FnMut() -> Result<()>,
}

impl Work<'_> {
    /// About 0.1 seconds.
    const BETWEEN_CHECKS: u64 = 1 << 24;

    fn add(&mut self, amount: u64) -> Result<()> {
        let before = *self.used;
        *self.used = before.saturating_add(amount);
        if *self.used > self.limit {
            return damaged("reading the older version takes too much work");
        }
        if *self.used / Self::BETWEEN_CHECKS != before / Self::BETWEEN_CHECKS {
            (self.check)()?;
        }
        Ok(())
    }
}

/// The windows of a patch, one after the other. Neither end ever moves back.
pub struct Windows<'a> {
    base: &'a mut dyn Base,
    segments: Vec<Segment>,
    /// Where every segment would end if all of them were in one window.
    ends: Vec<u64>,
    window: Vec<u8>,
    range: Range<usize>,
    /// The stream that the last segment was in, and the content of those around it.
    path: Vec<Step>,
    parents: Vec<Vec<u8>>,
    open: Option<Stream>,
    work: u64,
    work_limit: u64,
}

impl<'a> Windows<'a> {
    pub fn new(base: &'a mut dyn Base, segments: Vec<Segment>) -> Self {
        let ends = segments
            .iter()
            .scan(0, |end, segment| {
                *end += segment.len;
                Some(*end)
            })
            .collect();
        let work_limit = limits::base_work(base.size());
        Self {
            base,
            segments,
            ends,
            window: Vec::new(),
            range: 0..0,
            path: Vec::new(),
            parents: Vec::new(),
            open: None,
            work: 0,
            work_limit,
        }
    }

    pub fn base(&mut self) -> &mut dyn Base {
        self.base
    }

    pub fn work(&self) -> u64 {
        self.work
    }

    pub fn is_over_limit(&self) -> bool {
        self.work > self.work_limit
    }

    fn end(&self, segment: usize) -> u64 {
        segment.checked_sub(1).map_or(0, |i| self.ends[i])
    }

    /// The content of these segments. `check` is called from time to time and can stop
    /// everything.
    pub fn get(
        &mut self,
        range: Range<usize>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<&[u8]> {
        if range.start < self.range.start
            || range.end < self.range.end
            || range.start > range.end
            || range.end > self.segments.len()
        {
            return damaged("a window has an invalid place");
        }
        let len = self.end(range.end) - self.end(range.start);
        if len > limits::WINDOW as u64 {
            return damaged("a window is too large");
        }
        let kept = range.start.min(self.range.end);
        let gone = self.end(kept) - self.end(self.range.start);
        self.window.drain(..gone as usize);
        let next = range.start.max(self.range.end);
        self.range = range.clone();
        self.window.reserve_exact(len as usize - self.window.len());
        for i in next..range.end {
            self.read(i, check)?;
        }
        Ok(&self.window)
    }

    /// Appends a segment to the window.
    fn read(&mut self, index: usize, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        let work = &mut Work {
            used: &mut self.work,
            limit: self.work_limit,
            check,
        };
        let segment = &self.segments[index];
        let Some((step, around)) = segment.path.split_last() else {
            work.add(segment.len)?;
            let start = self.window.len();
            self.window.resize(start + segment.len as usize, 0);
            self.base.read_at(&mut self.window[start..], segment.from)?;
            return Ok(());
        };

        let mut stream = match self.open.take() {
            Some(open) if self.path == segment.path && open.position <= segment.from => open,
            _ => {
                let same = around
                    .iter()
                    .zip(&self.path)
                    .take_while(|(a, b)| a == b)
                    .count();
                self.parents.truncate(same);
                for (i, &parent) in around.iter().enumerate().skip(self.parents.len()) {
                    let source = &mut source(self.base, &self.parents, i);
                    let mut stream = Stream::open(parent, source, work)?;
                    let room = limits::PARENTS - self.parents.iter().map(Vec::len).sum::<usize>();
                    let mut content = Vec::new();
                    stream.read(room as u64 + 1, Some(&mut content), source, work)?;
                    if content.len() > room {
                        return damaged("a stream with parts inside is too long");
                    }
                    content.shrink_to_fit();
                    self.parents.push(content);
                }
                self.path.clone_from(&segment.path);
                let source = &mut source(self.base, &self.parents, around.len());
                Stream::open(*step, source, work)?
            }
        };
        let source = &mut source(self.base, &self.parents, around.len());
        let skip = segment.from - stream.position;
        let skipped = stream.read(skip, None, source, work)?;
        let read = stream.read(segment.len, Some(&mut self.window), source, work)?;
        if skipped + read != skip + segment.len {
            return damaged("a part goes on after the end of its stream");
        }
        self.open = Some(stream);
        Ok(())
    }
}

/// What the streams at one depth are read from.
enum Source<'a> {
    Base(&'a mut dyn Base),
    Content(&'a [u8]),
}

fn source<'a>(base: &'a mut dyn Base, parents: &'a [Vec<u8>], depth: usize) -> Source<'a> {
    match depth.checked_sub(1) {
        None => Source::Base(base),
        Some(parent) => Source::Content(&parents[parent]),
    }
}

impl Source<'_> {
    fn size(&self) -> u64 {
        match self {
            Source::Base(base) => base.size(),
            Source::Content(content) => content.len() as u64,
        }
    }

    fn read_at(&mut self, buf: &mut [u8], at: u64) -> Result<()> {
        match self {
            Source::Base(base) => base.read_at(buf, at)?,
            Source::Content(content) => {
                let at = at as usize;
                buf.copy_from_slice(&content[at..at + buf.len()]);
            }
        }
        Ok(())
    }
}

/// Input is read in pieces of this size.
const INPUT: usize = 1 << 16;
/// How far back DEFLATE can refer.
const HISTORY: usize = 1 << 15;
/// Length and type before the data of a PNG chunk, and the CRC after it.
const CHUNK_START: u64 = 8;
const CHUNK_END: u64 = 4;

/// A DEFLATE stream that is being read. The source is passed in every time.
struct Stream {
    state: Box<DecompressorOxide>,
    history: Box<[u8]>,
    /// The part of `history` that was decoded, but not read yet.
    ready: Range<usize>,
    /// Content before this position has been read.
    position: u64,
    block_ended: bool,
    ended: bool,

    input: Vec<u8>,
    input_used: usize,
    /// The rest of the current chunk, and all chunks after it. Without PNG there is
    /// just one chunk.
    chunk: Range<u64>,
    later: Range<u64>,
}

impl Stream {
    fn open(step: Step, source: &mut Source, work: &mut Work) -> Result<Self> {
        if step.end() > source.size() {
            return damaged("a part is outside of the stream around it");
        }
        let mut stream = Self {
            state: Box::default(),
            history: vec![0; HISTORY].into_boxed_slice(),
            ready: 0..0,
            position: 0,
            block_ended: true,
            ended: false,
            input: Vec::new(),
            input_used: 0,
            chunk: step.at..step.end(),
            later: step.end()..step.end(),
        };
        if step.png {
            check_chunks(step, source, work)?;
            stream.chunk = step.at..step.at;
            stream.later = step.at..step.end();
            // The zlib header may be spread over several chunks
            for _ in 0..2 {
                if stream.input_used == stream.input.len() && !stream.fill(source)? {
                    return damaged("a PNG image in the older version is too short");
                }
                stream.input_used += 1;
            }
        }
        Ok(stream)
    }

    /// Replaces the used input. Returns whether there is more.
    fn fill(&mut self, source: &mut Source) -> Result<bool> {
        while self.chunk.is_empty() && !self.later.is_empty() {
            let mut len = [0; 4];
            source.read_at(&mut len, self.later.start)?;
            let start = self.later.start + CHUNK_START;
            self.chunk = start..start + u64::from(u32::from_be_bytes(len));
            self.later.start = self.chunk.end + CHUNK_END;
        }
        let len = (self.chunk.end - self.chunk.start).min(INPUT as u64);
        self.input.resize(len as usize, 0);
        self.input_used = 0;
        source.read_at(&mut self.input, self.chunk.start)?;
        self.chunk.start += len;
        Ok(len > 0)
    }

    /// Reads up to `len` bytes of content, less only if the stream ends before.
    /// Without `out` they are skipped.
    fn read(
        &mut self,
        len: u64,
        mut out: Option<&mut Vec<u8>>,
        source: &mut Source,
        work: &mut Work,
    ) -> Result<u64> {
        let mut left = len;
        while left > 0 {
            if !self.ready.is_empty() {
                let len = (self.ready.len() as u64).min(left) as usize;
                let taken = self.ready.start..self.ready.start + len;
                work.add(len as u64)?;
                if let Some(out) = &mut out {
                    out.extend_from_slice(&self.history[taken.clone()]);
                }
                self.ready.start = taken.end;
                self.position += len as u64;
                left -= len as u64;
                continue;
            }
            if self.ended {
                break;
            }
            if self.block_ended {
                work.add(limits::WORK_PER_BLOCK)?;
                self.block_ended = false;
            }
            let more = self.input_used < self.input.len() || self.fill(source)?;
            let flags = inflate_flags::TINFL_FLAG_STOP_ON_BLOCK_BOUNDARY
                | if more {
                    inflate_flags::TINFL_FLAG_HAS_MORE_INPUT
                } else {
                    0
                }
                | if self.position < HISTORY as u64 {
                    // Rejects distances to before the start of the stream
                    inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
                } else {
                    0
                };
            let at = self.ready.end % HISTORY;
            let input = &self.input[self.input_used..];
            let (status, used, written) =
                decompress(&mut self.state, input, &mut self.history, at, flags);
            self.input_used += used;
            self.ready = at..at + written;
            match status {
                TINFLStatus::Done => self.ended = true,
                TINFLStatus::BlockBoundary => self.block_ended = true,
                TINFLStatus::HasMoreOutput => {}
                TINFLStatus::NeedsMoreInput if more => {}
                _ => return damaged("a stream of the older version is not valid"),
            }
        }
        Ok(len - left)
    }
}

/// Checks that a PNG step consists of whole IDAT chunks.
fn check_chunks(step: Step, source: &mut Source, work: &mut Work) -> Result<()> {
    let mut at = step.at;
    while at < step.end() {
        work.add(limits::WORK_PER_BLOCK)?;
        let mut head = [0; CHUNK_START as usize];
        if step.end() - at < CHUNK_START + CHUNK_END {
            return damaged("invalid PNG chunks in the older version");
        }
        source.read_at(&mut head, at)?;
        at += CHUNK_START + CHUNK_END;
        at += u64::from(u32::from_be_bytes(head[..4].try_into().unwrap()));
        if &head[4..] != b"IDAT" || at > step.end() {
            return damaged("invalid PNG chunks in the older version");
        }
    }
    Ok(())
}
