//! Splits streams that are too long for one group.

use adler2::Adler32;
use preflate_rs::PreflateStreamProcessor;

use crate::{
    catch_panic,
    plan::{self, LongStream, STREAM},
    rebuild::Group,
    recipe::{CORRECTION_LANE, Content, Deflate, Op, Part},
    unwrap,
};

/// Takes a stream apart, from front to back.
pub struct LongParts {
    stream: LongStream,
    processor: PreflateStreamProcessor,
    adler: Adler32,
    lane: Option<u8>,
    is_done: bool,
}

pub struct LongPart {
    pub content: Vec<u8>,
    pub corrections: Vec<u8>,
    pub stream_len: usize,
    adler: bool,
    part: Part,
    lane: u8,
}

impl LongParts {
    pub fn new(stream: LongStream) -> Self {
        Self {
            stream,
            processor: PreflateStreamProcessor::new(&unwrap::config()),
            adler: Adler32::new(),
            lane: None,
            is_done: false,
        }
    }

    /// `data` starts after the parts before. Ends early if a part cannot be handled.
    pub fn next(&mut self, data: &[u8]) -> Option<LongPart> {
        if self.is_done {
            return None;
        }
        let is_first = self.lane.is_none();
        if !is_first {
            self.processor.shrink_to_dictionary();
        }
        let start = &data[..data.len().min(STREAM)];
        let result = catch_panic(|| self.processor.decompress(start).ok())?;
        let stream_len = result.compressed_size;
        if stream_len == 0 {
            return None;
        }
        let content = self.processor.plain_text().text().to_vec();
        self.is_done = self.processor.is_done();
        self.adler.write_slice(&content);
        let LongStream { zlib, xml } = self.stream;
        let checksum = self.adler.checksum().to_be_bytes();
        Some(LongPart {
            adler: self.is_done && zlib && data[stream_len..].starts_with(&checksum),
            lane: *self
                .lane
                .get_or_insert_with(|| plan::classify(&content, xml, zlib)),
            content,
            corrections: result.corrections,
            stream_len,
            part: match (is_first, self.is_done) {
                (true, true) => Part::Whole,
                (true, false) => Part::First,
                (false, false) => Part::Middle,
                (false, true) => Part::Last,
            },
        })
    }
}

impl LongPart {
    /// Length in the original.
    pub fn source_len(&self) -> usize {
        self.stream_len + if self.adler { 4 } else { 0 }
    }

    pub fn continues(&self) -> bool {
        self.part.continues()
    }

    pub fn group(&self) -> Group {
        let mut group = Group {
            ops: vec![Op::Deflate(Deflate {
                adler: self.adler,
                part: self.part,
                content_len: self.content.len(),
                correction_len: self.corrections.len(),
                stream_len: self.stream_len,
                content: Content::Lane(self.lane),
            })],
            ..Default::default()
        };
        group.lanes[usize::from(self.lane)].clone_from(&self.content);
        group.lanes[usize::from(CORRECTION_LANE)].clone_from(&self.corrections);
        group
    }
}
