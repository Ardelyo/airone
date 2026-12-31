mod common;

use std::io::Write;

use airone_core::{
    Error, Mode, limits,
    testing::{
        Block, BlockKind, Codec, Content, Deflate, GroupEntry, Header, Kind, Op, Part, encode,
        write_footer,
    },
    unpack,
};
use common::*;
use sha2::{Digest, Sha256};

fn sample() -> Vec<u8> {
    let png = png(40, 30, 200);
    let inner = zip(&[("c.xml", &Random(1).text(2000)), ("d.png", &png)]);
    let jpeg = JPEG;
    zip(&[
        ("a.xml", &Random(2).text(3000)),
        ("b.zip", &inner),
        ("e.jpg", jpeg),
    ])
}

#[test]
fn every_changed_bit_is_noticed() {
    let data = zip(&[("a.xml", &Random(3).text(600))]);
    let packed = try_pack(&data, Mode::Standard).unwrap();
    for at in 0..packed.len() {
        for bit in 0..8 {
            let mut bad = packed.clone();
            bad[at] ^= 1 << bit;
            assert!(try_unpack(&bad).is_err(), "byte {at}, bit {bit}");
        }
    }
    for end in 0..packed.len() {
        assert!(try_unpack(&packed[..end]).is_err(), "cut off at {end}");
    }
    assert!(try_unpack(&[&packed[..], b"\0"].concat()).is_err());
    assert!(try_unpack(&[&packed[..], &packed].concat()).is_err());
}

#[test]
fn the_output_limit_is_checked_first() {
    let packed = try_pack(&sample(), Mode::Standard).unwrap();
    let mut out = Vec::new();
    let size = sample().len() as u64;
    let result = unpack(&mut &packed[..], &mut out, Some(size - 1), &mut |_, _| {
        Ok(())
    });
    assert!(matches!(result, Err(Error::TooLarge { original_size }) if original_size == size));
    assert!(out.is_empty());
    unpack(&mut &packed[..], &mut out, Some(size), &mut |_, _| Ok(())).unwrap();
}

/// A file in the form that a hostile writer would edit before adding valid hashes.
#[derive(Clone)]
struct Parts {
    size: u64,
    max_content: u32,
    /// Lane blocks and the recipe.
    groups: Vec<Vec<(BlockKind, Vec<u8>)>>,
    sha256: [u8; 32],
}

impl Parts {
    fn read(packed: &[u8], original: &[u8]) -> Self {
        let mut src = packed;
        let header = Header::read(&mut src).unwrap();
        let mut groups = vec![Vec::new()];
        loop {
            let block = Block::read(&mut src).unwrap();
            if block.kind == BlockKind::Footer {
                groups.pop();
                return Self {
                    size: header.original_size,
                    max_content: header.max_content,
                    groups,
                    sha256: Sha256::digest(original).into(),
                };
            }
            groups
                .last_mut()
                .unwrap()
                .push((block.kind, block.decompress().unwrap()));
            if block.kind == BlockKind::Recipe {
                groups.push(Vec::new());
            }
        }
    }

    /// One group with this recipe.
    fn new(size: u64, lanes: &[(u8, Vec<u8>)], ops: &[Op]) -> Self {
        let mut group: Vec<_> = lanes
            .iter()
            .flat_map(|(lane, data)| {
                data.chunks(limits::BLOCK)
                    .map(|c| (BlockKind::Lane(*lane), c.to_vec()))
            })
            .collect();
        group.push((BlockKind::Recipe, encode(ops)));
        Self {
            size,
            max_content: limits::CONTENT as u32,
            groups: vec![group],
            sha256: [0; 32],
        }
    }

    /// `output_lens` are the lengths for the index.
    fn write(&self, output_lens: &[u64]) -> Vec<u8> {
        let header = Header {
            kind: Kind::File,
            original_size: self.size,
            max_content: self.max_content,
        };
        let mut out = header.to_bytes().to_vec();
        let mut entries = Vec::new();
        let mut output_position = 0;
        for (i, group) in self.groups.iter().enumerate() {
            let output_len = output_lens.get(i).copied().unwrap_or(0);
            let blocks: Vec<_> = group
                .iter()
                .map(|(kind, data)| match kind {
                    BlockKind::Skippable(kind) => skippable(*kind, data.len()),
                    _ => Block::compress(*kind, data, 1).unwrap(),
                })
                .collect();
            let skipped = blocks
                .iter()
                .take_while(|block| matches!(block.kind, BlockKind::Skippable(_)))
                .map(|block| block.data.len() + 24);
            let position = out.len() + skipped.sum::<usize>();
            entries.push(GroupEntry {
                position: position as u64,
                output_position,
                output_len,
                entry_point: i as u64,
            });
            output_position += output_len;
            blocks.iter().for_each(|b| b.write(&mut out).unwrap());
        }
        let position = out.len() as u64;
        write_footer(&mut out, position, &entries, &self.sha256).unwrap();
        out
    }

    fn error(&self) -> String {
        try_unpack(&self.write(&[self.size]))
            .unwrap_err()
            .to_string()
    }
}

#[test]
fn edited_files_with_valid_hashes_never_crash() {
    let original = sample();
    let parts = Parts::read(&try_pack(&original, Mode::Standard).unwrap(), &original);
    // The test itself must be right: unedited parts give a valid file
    let lens = [original.len() as u64];
    assert!(try_unpack(&parts.write(&lens)).unwrap() == original);
    let lanes: Vec<_> = parts.groups[0].iter().map(|block| block.0).collect();
    for kind in [BlockKind::Lane(6), BlockKind::Lane(7), BlockKind::Recipe] {
        assert!(lanes.contains(&kind), "the sample does not cover {kind:?}");
    }

    std::thread::scope(|scope| {
        for thread in 0..4 {
            let (parts, original) = (&parts, &original);
            scope.spawn(move || {
                let mut random = Random(100 + thread);
                for _ in 0..5000 {
                    let mut bad = parts.clone();
                    for _ in 0..1 + random.below(3) {
                        edit(&mut bad.groups[0], &mut random);
                    }
                    if let Ok(restored) = try_unpack(&bad.write(&lens)) {
                        assert!(restored == *original);
                    }
                }
            });
        }
    });
}

fn edit(group: &mut [(BlockKind, Vec<u8>)], random: &mut Random) {
    // The recipe, corrections and Lepton data are more interesting than content
    let first = group.len() - 3 + random.below(3);
    let index = if random.below(5) == 0 {
        random.below(group.len())
    } else {
        first
    };
    let data = &mut group[index].1;
    let at = random.below(data.len());
    match random.below(5) {
        0 => data[at] ^= 1 << random.below(8),
        1 => data[at] = [0, 1, 0x7f, 0x80, 0xff][random.below(5)],
        2 => data.insert(at, random.next() as u8),
        3 if data.len() > 1 => drop(data.remove(at)),
        _ => {
            let end = (at + 1 + random.below(8)).min(data.len());
            data[at..end].fill_with(|| random.next() as u8);
        }
    }
}

fn whole(
    content_len: usize,
    correction_len: usize,
    stream_len: usize,
    content: Content,
) -> Deflate {
    Deflate {
        adler: false,
        part: Part::Whole,
        content_len,
        correction_len,
        stream_len,
        content,
    }
}

#[test]
fn every_rule_of_a_recipe_is_enforced() {
    let raw = |lane, len| Op::Raw { lane, len };
    let one = |op: Op| Parts::new(1, &[(0, vec![1])], &[op]);
    let leaf = || whole(1, 0, 1, Content::Lane(0));
    let part = |part, adler| Deflate {
        part,
        adler,
        ..leaf()
    };
    let jpeg = |output_len, memory_units| Op::Jpeg {
        lepton_len: 0,
        output_len,
        memory_units,
    };
    let png = |chunks: Vec<usize>, stream| Op::Png {
        zlib_header: [0x78, 0x9c],
        chunks,
        stream,
    };
    let mut deep = raw(0, 1);
    for _ in 0..4 {
        deep = Op::Deflate(whole(1, 0, 1, Content::Nested(vec![deep])));
    }
    let nested = |len| Op::Deflate(whole(len, 0, 1, Content::Nested(vec![raw(0, 1)])));
    let zeros = |len| vec![(0, vec![0; len])];
    let empty: Vec<_> = (0..=limits::STREAMS)
        .map(|_| Op::Deflate(whole(0, 0, 1, Content::Lane(0))))
        .collect();

    let cases = [
        ("an empty copy", one(raw(0, 0))),
        ("a recipe does not match its content", one(raw(1, 1))),
        ("a recipe does not match its content", one(raw(0, 2))),
        ("unknown lane", one(raw(6, 1))),
        ("nested too deeply", one(deep)),
        ("nested operations do not match", one(nested(2))),
        (
            "builds too much data",
            one(Op::Deflate(whole(
                1,
                0,
                64 * MIB,
                Content::Nested(vec![raw(0, 1)]),
            ))),
        ),
        ("length out of range", one(raw(0, 64 * MIB + 1))),
        (
            "invalid stream recipe",
            one(Op::Deflate(whole(1, 0, 0, Content::Lane(0)))),
        ),
        (
            "invalid stream recipe",
            one(Op::Deflate(part(Part::First, true))),
        ),
        (
            "a long stream has no beginning",
            one(Op::Deflate(part(Part::Middle, false))),
        ),
        (
            "a long stream has no beginning",
            Parts::new(5, &zeros(1), &[Op::Deflate(part(Part::Last, true))]),
        ),
        (
            "invalid stream recipe",
            one(Op::Deflate(whole(
                1,
                0,
                1,
                Content::Nested(vec![Op::Deflate(part(Part::First, false))]),
            ))),
        ),
        (
            "shares its group",
            Parts::new(
                2,
                &zeros(2),
                &[raw(0, 1), Op::Deflate(part(Part::First, false))],
            ),
        ),
        ("invalid JPEG recipe", one(jpeg(0, 1))),
        ("invalid JPEG recipe", one(jpeg(1, 0))),
        ("invalid JPEG recipe", one(jpeg(1, 192 * 16 + 1))),
        (
            "images of a recipe are too large",
            Parts::new(3, &[], &vec![jpeg(1, 192 * 16); 3]),
        ),
        ("invalid number of PNG chunks", one(png(vec![], leaf()))),
        ("invalid PNG recipe", one(png(vec![7], leaf()))),
        (
            "invalid PNG recipe",
            one(png(vec![8], part(Part::Whole, true))),
        ),
        (
            "PNG chunks are too long",
            one(png(vec![64 * MIB, 1], part(Part::Whole, true))),
        ),
        ("too many streams", Parts::new(1, &zeros(1), &empty)),
        (
            "a group is too large",
            Parts::new(1, &zeros(32 * MIB + 1), &[raw(0, 32 * MIB + 1)]),
        ),
        (
            "more data than announced",
            Parts::new(1, &zeros(2), &[raw(0, 2)]),
        ),
        (
            "less data than announced",
            Parts::new(3, &zeros(2), &[raw(0, 2)]),
        ),
        (
            "does not match the original",
            Parts::new(2, &zeros(2), &[raw(0, 2)]),
        ),
        (
            "a DEFLATE stream cannot be rebuilt",
            one(Op::Deflate(leaf())),
        ),
    ];
    for (expected, parts) in cases {
        let error = parts.error();
        assert!(
            error.contains(expected),
            "expected {expected:?}, got {error:?}"
        );
    }

    let mut unknown = one(raw(0, 1));
    unknown.groups[0].last_mut().unwrap().1[0] = 9;
    assert!(unknown.error().contains("unknown operation"));

    // Each one is small in the file, but not in memory
    let copies = vec![raw(0, 1); limits::OPERATIONS + 1];
    let many = Parts::new(copies.len() as u64, &[(0, vec![0; copies.len()])], &copies);
    assert!(many.error().contains("too many operations"));
}

/// The matches in this file can only be found by searching the whole window every time.
/// Without a limit on that, 421 bytes keep a reader busy for 10 seconds, and a little
/// more for hours.
#[test]
fn a_recipe_cannot_ask_for_endless_searching() {
    // The second file exceeds the limit with its very last match
    for file in [
        &include_bytes!("data/slow.air")[..],
        include_bytes!("data/one_search_more.air"),
    ] {
        let error = try_unpack(file).unwrap_err();
        assert!(error.to_string().contains("cannot be rebuilt"));
    }
}

/// 545 bytes with 100 images of 10,000 x 10,000 empty pixels, cut off after two bytes.
/// Decoding all of them takes 45 seconds.
#[test]
fn images_cannot_be_much_larger_than_their_jpeg() {
    let file = include_bytes!("data/empty_images.air");
    let error = try_unpack(file).unwrap_err().to_string();
    assert!(error.contains("images of a recipe are too large"));

    // One of them is still too large for two bytes
    let mut parts = Parts::read(file, b"");
    for (_, data) in &mut parts.groups[0] {
        data.truncate(data.len() / 100);
    }
    parts.size /= 100;
    assert!(parts.error().contains("a JPEG image cannot be rebuilt"));
}

/// 407 bytes with 200 images, none of which is too large for its JPEG. A full group of
/// them takes 15 minutes of processor time.
#[test]
fn the_images_of_a_group_are_limited_together() {
    let error = try_unpack(include_bytes!("data/many_images.air")).unwrap_err();
    let error = error.to_string();
    assert!(error.contains("images of a recipe are too large"));
}

/// Blocks without content take time, but no search steps.
#[test]
fn a_recipe_cannot_ask_for_endless_blocks() {
    for file in [
        // One stream with 2.4 million blocks
        &include_bytes!("data/empty_blocks.air")[..],
        // 13,000 streams with 4,081 blocks each
        include_bytes!("data/many_empty_blocks.air"),
    ] {
        let error = try_unpack(file).unwrap_err();
        assert!(error.to_string().contains("cannot be rebuilt"));
    }
}

#[test]
fn blocks_must_be_in_order_and_full() {
    let lane = |lane, len| (BlockKind::Lane(lane), vec![0; len]);
    let raw = |lane, len| Op::Raw { lane, len };
    let mut parts = Parts::new(3, &[], &[raw(0, 1), raw(1, 2)]);
    let recipe = parts.groups[0].remove(0);
    for blocks in [
        vec![lane(1, 2), lane(0, 1)],
        vec![lane(0, 1), lane(1, 1), lane(1, 1)],
    ] {
        parts.groups[0] = [blocks, vec![recipe.clone()]].concat();
        assert!(parts.error().contains("out of order"));
    }
    parts.groups[0] = vec![lane(0, 1), lane(1, 2)];
    assert!(parts.error().contains("a group has no recipe"));

    // The limit in the header counts, too
    parts.groups[0].push(recipe);
    parts.sha256 = Sha256::digest([0; 3]).into();
    assert_eq!(try_unpack(&parts.write(&[3])).unwrap(), [0; 3]);
    parts.max_content = 2;
    assert!(parts.error().contains("a group is too large"));
}

#[test]
fn a_wrong_index_is_an_error() {
    let mut parts = Parts::new(2, &[(0, vec![7, 7])], &[Op::Raw { lane: 0, len: 2 }]);
    parts.sha256 = Sha256::digest([7, 7]).into();
    assert_eq!(try_unpack(&parts.write(&[2])).unwrap(), [7, 7]);
    let error = try_unpack(&parts.write(&[1])).unwrap_err().to_string();
    assert!(error.contains("the index does not match"));
}

#[test]
fn a_block_cannot_expand_beyond_its_length() {
    let bomb = zstd::bulk::compress(&vec![0; limits::BLOCK], 1).unwrap();
    for original_len in [bomb.len() as u32 + 1, limits::BLOCK as u32 - 1] {
        let block = Block {
            kind: BlockKind::Lane(0),
            codec: Codec::Zstd,
            original_len,
            data: bomb.clone(),
        };
        assert!(block.decompress().is_err());
    }
}

#[test]
fn a_block_is_exactly_one_small_zstd_frame() {
    let data = vec![7; 1000];
    let block = |data| Block {
        kind: BlockKind::Lane(0),
        codec: Codec::Zstd,
        original_len: 1000,
        data,
    };
    let frame = |data: &[u8]| zstd::bulk::compress(data, 3).unwrap();
    let with_window = |log| {
        let mut encoder = zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
        encoder.window_log(log).unwrap();
        encoder.write_all(&data).unwrap();
        encoder.flush().unwrap();
        encoder.finish().unwrap()
    };
    let skipped = b"\x50\x2a\x4d\x18\x01\0\0\0x";
    assert!(block(frame(&data)).decompress().unwrap() == data);
    assert!(block(with_window(22)).decompress().unwrap() == data);
    for bad in [
        with_window(23),
        [frame(&data[..500]), frame(&data[500..])].concat(),
        [skipped, &frame(&data)[..]].concat(),
        [&frame(&data)[..], skipped].concat(),
        [&frame(&data)[..], b"x"].concat(),
    ] {
        assert!(block(bad).decompress().is_err());
    }
}

#[test]
fn blocks_to_skip_are_only_allowed_after_the_header() {
    let mut parts = Parts::new(2, &[(0, vec![7, 7])], &[Op::Raw { lane: 0, len: 2 }]);
    parts.sha256 = Sha256::digest([7, 7]).into();
    // Their hash is checked, but not what they contain
    let extra = |kind, len| (BlockKind::Skippable(kind), vec![1; len]);
    parts.groups[0].insert(0, extra(128, 0));
    parts.groups[0].insert(1, extra(255, limits::SKIPPABLE - 2 * 24));
    let file = parts.write(&[2]);
    assert_eq!(try_unpack(&file).unwrap(), [7, 7]);
    let mut changed = file.clone();
    changed[32 + 24 + 24 + 5] ^= 1;
    assert!(try_unpack(&changed).is_err());
    parts.groups[0][1].1.push(1);
    assert!(parts.error().contains("too large"));

    let last = parts.groups[0].len();
    for at in [1, last - 2] {
        let mut parts = parts.clone();
        parts.groups[0].drain(..2);
        parts.groups[0].insert(at, extra(128, 5));
        assert!(parts.error().contains("does not belong here"));
    }
}

#[test]
fn unknown_kinds_of_blocks_and_files_are_errors() {
    let file = try_pack(b"some text", Mode::Standard).unwrap();
    let hash = |file: &mut Vec<u8>, from: usize, to: usize, skip: usize| {
        let mut hash = twox_hash::XxHash64::with_seed(0);
        std::hash::Hasher::write(&mut hash, &file[from..from + 16.min(to - from)]);
        std::hash::Hasher::write(&mut hash, &file[from + skip..to]);
        std::hash::Hasher::finish(&hash).to_le_bytes()
    };
    for kind in [0, 6, 127] {
        let mut file = file.clone();
        file[32] = kind;
        let end = 32 + 24 + u32::from_le_bytes(file[40..44].try_into().unwrap()) as usize;
        let sum = hash(&mut file, 32, end, 24);
        file[48..56].copy_from_slice(&sum);
        let error = try_unpack(&file).unwrap_err().to_string();
        assert!(error.contains("block"), "{error}");
    }
    let mut unknown = file;
    unknown[5] = 2;
    let sum = hash(&mut unknown, 0, 24, 16);
    unknown[24..32].copy_from_slice(&sum);
    let error = try_unpack(&unknown).unwrap_err().to_string();
    assert!(error.contains("newer version"), "{error}");
}
