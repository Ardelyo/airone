//! Distributes unwrapped streams over the lanes and writes down how to undo that.

use std::ops::Range;

use crate::{
    rebuild::Group,
    recipe::{CORRECTION_LANE, Content, Deflate, JPEG_LANE, LANES, Op, Part},
    unwrap::{Item, ItemKind},
};

/// Also returns which item each operation came from.
pub fn group(source: &[u8], items: &[Item]) -> (Group, Vec<Option<usize>>) {
    let mut lanes: [Vec<u8>; LANES] = Default::default();
    let (ops, item_of_op) = operations(source, items, 0, &mut lanes);
    (Group { lanes, ops }, item_of_op)
}

pub fn operations(
    source: &[u8],
    items: &[Item],
    lane: u8,
    lanes: &mut [Vec<u8>; LANES],
) -> (Vec<Op>, Vec<Option<usize>>) {
    let mut ops = Vec::new();
    let mut item_of_op = Vec::new();
    let mut done = 0;
    let copy = |range: Range<usize>, ops: &mut Vec<Op>, lanes: &mut [Vec<u8>; LANES]| {
        if range.is_empty() {
            return false;
        }
        lanes[usize::from(lane)].extend_from_slice(&source[range.clone()]);
        ops.push(Op::Raw {
            lane,
            len: range.len(),
        });
        true
    };
    for (i, item) in items.iter().enumerate() {
        if copy(done..item.range.start, &mut ops, lanes) {
            item_of_op.push(None);
        }
        done = item.range.end;
        ops.push(operation(item, lanes));
        item_of_op.push(Some(i));
    }
    if copy(done..source.len(), &mut ops, lanes) {
        item_of_op.push(None);
    }
    (ops, item_of_op)
}

fn operation(item: &Item, lanes: &mut [Vec<u8>; LANES]) -> Op {
    match &item.kind {
        ItemKind::Jpeg {
            lepton,
            memory_units,
        } => {
            lanes[usize::from(JPEG_LANE)].extend_from_slice(lepton);
            Op::Jpeg {
                lepton_len: lepton.len(),
                output_len: item.range.len(),
                memory_units: *memory_units,
            }
        }
        ItemKind::Deflate {
            adler,
            png,
            lane,
            content,
            corrections,
            stream_len,
            children,
        } => {
            lanes[usize::from(CORRECTION_LANE)].extend_from_slice(corrections);
            let stream = Deflate {
                adler: *adler,
                part: Part::Whole,
                content_len: content.len(),
                correction_len: corrections.len(),
                stream_len: *stream_len,
                content: if children.is_empty() {
                    lanes[usize::from(*lane)].extend_from_slice(content);
                    Content::Lane(*lane)
                } else {
                    Content::Nested(operations(content, children, *lane, lanes).0)
                },
            };
            match png {
                None => Op::Deflate(stream),
                Some(png) => Op::Png {
                    zlib_header: png.zlib_header,
                    chunks: png.chunks.iter().map(|c| c.len()).collect(),
                    stream,
                },
            }
        }
    }
}
