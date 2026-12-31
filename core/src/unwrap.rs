//! Turns planned streams into content and corrections.

use std::ops::Range;

use preflate_rs::{PreflateConfig, PreflateStreamProcessor};
use rayon::prelude::*;

use crate::{
    catch_panic, emit, jpeg,
    plan::{Node, NodeKind, Png, png_data},
    recipe::LANES,
};

/// A stream in the form in which it is stored. `range` is its place in the parent.
pub struct Item {
    pub range: Range<usize>,
    pub kind: ItemKind,
}

pub enum ItemKind {
    Deflate {
        adler: bool,
        png: Option<Png>,
        lane: u8,
        content: Vec<u8>,
        corrections: Vec<u8>,
        stream_len: usize,
        children: Vec<Item>,
    },
    Jpeg {
        lepton: Vec<u8>,
        memory_units: usize,
    },
}

/// Streams that cannot be rebuilt are left out. Without `keep_large`, so are those that
/// would not get smaller. A patch keeps them, because the older version may have
/// similar content.
pub fn unwrap_all(nodes: Vec<Node>, source: &[u8], keep_large: bool) -> Vec<Item> {
    nodes
        .into_par_iter()
        .filter_map(|node| unwrap(node, source, keep_large))
        .collect()
}

fn unwrap(node: Node, source: &[u8], keep_large: bool) -> Option<Item> {
    let original = &source[node.range.clone()];
    match node.kind {
        NodeKind::Jpeg { memory_units } => {
            let lepton = jpeg::encode(original, memory_units)?;
            (lepton.len() < original.len()).then_some(Item {
                range: node.range,
                kind: ItemKind::Jpeg {
                    lepton,
                    memory_units,
                },
            })
        }
        NodeKind::Deflate {
            adler,
            png,
            lane,
            content,
            children,
        } => {
            let trailer = if adler { 4 } else { 0 };
            let corrections = match &png {
                Some(png) => {
                    let data = png_data(source, &png.chunks);
                    find_corrections(&data[2..data.len() - trailer])
                }
                None => find_corrections(&original[..original.len() - trailer]),
            }?;
            let stream_len = match &png {
                Some(png) => png.chunks.iter().map(|c| c.len()).sum::<usize>() - 6,
                None => original.len() - trailer,
            };
            let children = unwrap_all(children, &content, keep_large);
            let stored_len = || {
                if children.is_empty() {
                    compressed_len(&content)
                } else {
                    // Together, because many small files only become smaller that way
                    let mut lanes: [Vec<u8>; LANES] = Default::default();
                    emit::operations(&content, &children, lane, &mut lanes);
                    lanes.iter().map(|lane| compressed_len(lane)).sum()
                }
            };
            if !keep_large
                && !is_worth_it(stored_len(), content.len(), corrections.len(), stream_len)
            {
                return None;
            }
            Some(Item {
                range: node.range,
                kind: ItemKind::Deflate {
                    adler,
                    png,
                    lane,
                    content,
                    corrections,
                    stream_len,
                    children,
                },
            })
        }
    }
}

/// `verify_compression` is off because every group is rebuilt before it is written.
pub fn config() -> PreflateConfig {
    PreflateConfig {
        max_chain_length: preflate_rs::MAX_CHAIN,
        plain_text_limit: crate::plan::STREAM,
        verify_compression: false,
    }
}

fn find_corrections(stream: &[u8]) -> Option<Vec<u8>> {
    catch_panic(|| {
        let mut processor = PreflateStreamProcessor::new(&config());
        let result = processor.decompress(stream).ok()?;
        (processor.is_done() && result.compressed_size == stream.len())
            .then_some(result.corrections)
    })
}

/// Quick estimate of how long `content` is when it is stored.
pub fn compressed_len(content: &[u8]) -> usize {
    zstd::bulk::compress(content, 6).map_or(content.len(), |data| data.len())
}

/// `stored_len` is the compressed length of the content. Small streams may lose a
/// little on their own, because they gain from being compressed with similar ones.
pub fn is_worth_it(
    stored_len: usize,
    content_len: usize,
    correction_len: usize,
    stream_len: usize,
) -> bool {
    let small = stream_len < 1 << 16
        && correction_len * 12 < stream_len
        && content_len * 10 > stream_len * 13
        && stored_len * 4 < stream_len * 5 + 1024;
    small || stored_len + correction_len < stream_len + stream_len / 50
}
