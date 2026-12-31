//! Opening patches that were written by hand.

mod common;

use airone_core::{
    BaseId, Error, base_id, info, limits,
    testing::{
        Block, BlockKind, Codec, Content, Deflate, Group, Op, Part, Step, encode_group,
        encode_segments,
    },
    unpack_patch,
};
use common::*;

fn raw(len: usize) -> Op {
    Op::Raw { lane: 0, len }
}

fn copy(from: u64, len: u64) -> Op {
    Op::Copy { from, len }
}

/// The groups of a normal AIR2 file.
fn groups(file: &[u8]) -> Vec<Group> {
    let mut src = &file[32..];
    let (mut groups, mut blocks) = (Vec::new(), Vec::new());
    loop {
        let block = Block::read(&mut src).unwrap();
        if block.kind == BlockKind::Footer {
            return groups;
        }
        let ends = block.kind == BlockKind::Recipe;
        blocks.push(block);
        if ends {
            groups.push(Group::from_blocks(&std::mem::take(&mut blocks)).unwrap());
        }
    }
}

/// `new` as a patch with the recipes of a normal file. The whole base is the window.
fn convert(base: &[u8], new: &[u8]) -> (Patch, Vec<Group>) {
    let groups = groups(&try_pack(new, airone_core::Mode::Standard).unwrap());
    let mut patch = Patch::new(base, new, &[bytes(0, base.len() as u64)], &[]);
    for group in &groups {
        let output_len = group.ops.iter().map(Op::output_len).sum();
        patch.output_lens.push(output_len);
        patch
            .groups
            .push(encode_group(group, 0..1, base, 9).unwrap());
    }
    (patch, groups)
}

fn error(patch: &Patch, base: &[u8]) -> String {
    try_apply(&patch.write(), base).unwrap_err().to_string()
}

#[test]
fn copies_and_new_bytes() {
    let base = Random(1).text(5000);
    let new = [&base[..1000], b"new", &base[500..], &base[..1]].concat();
    let ops = vec![copy(0, 1000), raw(3), copy(500, 4500), copy(0, 1)];
    let patch = Patch::new(&base, &new, &[], &[(0..0, &[(0, b"new")], ops)]);
    assert!(try_apply(&patch.write(), &base).unwrap() == new);

    let file = patch.write();
    assert_eq!(base_id(&mut &file[..]).unwrap(), Some(id(&base)));
    let info = info(&mut &file[..]).unwrap();
    assert_eq!(info.base, Some(id(&base)));
    assert_eq!(info.original_size, new.len() as u64);
    assert_eq!((info.groups, info.lanes[0]), (1, (3, 0)));
    assert_eq!(info.packed_size, file.len() as u64);
}

#[test]
fn windows_move_from_group_to_group() {
    let mut random = Random(2);
    let text = random.text(200_000);
    let packed = deflate(&text);
    let base = [&packed[..], b"tail"].concat();
    let path = [step(0, packed.len())];
    let segments = [
        part(&path, 0, 80_000),
        part(&path, 80_000, 80_000),
        part(&path, 160_000, 40_000),
        bytes(packed.len() as u64, 4),
    ];
    let first = &text[10_000..70_000];
    let second = [&text[90_000..190_000], b"tail"].concat();
    let new = [first, &second, b"tail"].concat();
    let patch = Patch::new(
        &base,
        &new,
        &segments,
        &[
            (0..1, &[(0, first)], vec![raw(first.len())]),
            (1..4, &[(0, &second)], vec![raw(second.len())]),
            (4..4, &[], vec![copy(packed.len() as u64, 4)]),
        ],
    );
    // The windows are worth something
    assert!(patch.write().len() < 1000, "{}", patch.write().len());
    assert!(try_apply(&patch.write(), &base).unwrap() == new);

    let mut backwards = patch.clone();
    backwards.groups.swap(0, 1);
    backwards.output_lens.swap(0, 1);
    assert!(error(&backwards, &base).contains("invalid place"));
}

#[test]
fn rebuilt_streams_and_long_ones() {
    let base = Random(3).text(50_000);
    let new = zip(&[("a", &base[10_000..40_000]), ("b", &base[..9000])]);
    let (patch, groups) = convert(&base, &new);
    let streams = groups[0]
        .ops
        .iter()
        .filter(|op| matches!(op, Op::Deflate(_)));
    assert_eq!(streams.count(), 2);
    assert!(patch.write().len() < 1000, "{}", patch.write().len());
    assert!(try_apply(&patch.write(), &base).unwrap() == new);

    // A stream that is too long for one group. Its parts share an entry point.
    let new = gzip(&base.repeat(1200));
    let (mut patch, groups) = convert(&base, &new);
    let mut entry_point = 0;
    for (i, group) in groups.iter().enumerate() {
        if !matches!(group.ops[0].long_part(), Some(Part::Middle | Part::Last)) {
            entry_point = i as u64;
        }
        patch.entry_points.push(entry_point);
    }
    assert!(patch.entry_points.windows(2).any(|pair| pair[0] == pair[1]));
    assert!(try_apply(&patch.write(), &base).unwrap() == new);
}

#[test]
fn the_right_base_file_is_needed_before_anything_is_written() {
    let base = Random(4).text(3_000_000);
    let patch = Patch::new(&base, &base, &[], &[(0..0, &[], vec![copy(0, 3_000_000)])]);
    let file = patch.write();
    let expected = id(&base);

    let result = try_unpack(&file);
    assert!(matches!(result, Err(Error::NeedsBase(id)) if id == expected));
    let mut changed = base.clone();
    changed[2_999_999] ^= 1;
    let longer = [&base[..], b"x"].concat();
    for wrong in [&changed[..], &longer, &base[1..], b""] {
        let mut out = Vec::new();
        let result = apply_to(&file, &mut { wrong }, &mut out);
        assert!(matches!(result, Err(Error::WrongBase(id)) if id == expected));
        assert!(out.is_empty());
    }

    // Files that are no patches do not care
    let plain = try_pack(&base[..1000], airone_core::Mode::Standard).unwrap();
    assert_eq!(base_id(&mut &plain[..]).unwrap(), None);
    assert!(try_apply(&plain, b"anything").unwrap() == base[..1000]);
    let mut out = Vec::new();
    let result = unpack_patch(
        &mut &file[..],
        &mut &base[..],
        &mut out,
        Some(1000),
        &mut |_, _| Ok(()),
    );
    assert!(matches!(result, Err(Error::TooLarge { .. })));
}

#[test]
fn copies_have_rules() {
    let base = vec![7; 1000];
    let one = |op: Op| {
        let mut patch = Patch::new(&base, b"", &[], &[(0..0, &[], vec![op])]);
        patch.header.original_size = u64::MAX;
        error(&patch, &base)
    };
    for op in [
        copy(0, 0),
        copy(u64::MAX, 1), // one byte before the start
        copy(999, 2),
        copy(1000, 1),
        copy(5, u64::MAX),
        copy(u64::MAX - 3, 100),
    ] {
        assert!(one(op).contains("outside of the older version"));
    }

    let nested = Op::Deflate(Deflate {
        adler: false,
        part: Part::Whole,
        content_len: 5,
        correction_len: 0,
        stream_len: 10,
        content: Content::Nested(vec![copy(0, 5)]),
    });
    assert!(one(nested).contains("unknown operation"));

    // Not in files without a base
    let patch = Patch::new(&base, &base, &[], &[(0..0, &[], vec![copy(0, 1000)])]);
    let mut file = patch.clone();
    file.header.kind = airone_core::testing::Kind::File;
    file.list.clear();
    let error = try_unpack(&file.write()).unwrap_err().to_string();
    assert!(error.contains("does not belong here"), "{error}");
}

#[test]
fn all_copies_together_are_limited() {
    let base = vec![7; 1000];
    let run = |ops: Vec<Op>, len: usize| {
        let groups: Vec<HandMade> = ops
            .chunks(limits::OPERATIONS)
            .map(|ops| (0..0, &[][..], ops.to_vec()))
            .collect();
        try_apply(
            &Patch::new(&base, &vec![7; len], &[], &groups).write(),
            &base,
        )
    };
    assert_eq!(run(vec![copy(0, 1000); 16], 16_000).unwrap(), [7; 16_000]);
    let ops = [vec![copy(0, 1000); 16], vec![copy(0, 1)]].concat();
    assert!(
        run(ops, 16_001)
            .unwrap_err()
            .to_string()
            .contains("copies too much")
    );

    let most = 1000 / 16 + limits::OPERATIONS;
    assert_eq!(limits::copies(1000), most as u64);
    let big = vec![7; 100_000];
    let most = limits::copies(big.len() as u64) as usize;
    for (count, allowed) in [(most, true), (most + 1, false)] {
        let all = vec![copy(0, 1); count];
        let groups: Vec<HandMade> = all
            .chunks(limits::OPERATIONS)
            .map(|ops| (0..0, &[][..], ops.to_vec()))
            .collect();
        let patch = Patch::new(&big, &vec![7; count], &[], &groups);
        assert_eq!(try_apply(&patch.write(), &big).is_ok(), allowed);
    }
}

#[test]
fn one_copy_can_be_longer_than_a_group() {
    let base = vec![5; 100 * MIB];
    let len = base.len() as u64;
    let patch = Patch::new(&base, &base, &[], &[(0..0, &[], vec![copy(0, len)])]);
    let file = patch.write();
    let (mut out, mut reports) = (Vec::new(), 0);
    unpack_patch(
        &mut &file[..],
        &mut &base[..],
        &mut out,
        None,
        &mut |_, _| {
            reports += 1;
            Ok(())
        },
    )
    .unwrap();
    assert!(out == base);
    assert!(reports >= 100);
}

#[test]
fn patch_groups_have_rules() {
    let base = Random(5).text(100_000);
    let good = Patch::new(
        &base,
        &base[..50_000],
        &[bytes(0, 60_000)],
        &[(0..1, &[(0, &base[..50_000])], vec![raw(50_000)])],
    );
    assert!(try_apply(&good.write(), &base).is_ok());
    // First segment, count, eight lanes (the first has three bytes), recipe
    let head = 2 + 3 + 7 + 1;
    let with = |change: &dyn Fn(&mut Block)| {
        let mut patch = good.clone();
        change(&mut patch.groups[0]);
        error(&patch, &base)
    };
    let frame = |data: &[u8], window_log| {
        let mut encoder = zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
        encoder.window_log(window_log).unwrap();
        encoder.include_contentsize(false).unwrap();
        std::io::Write::write_all(&mut encoder, data).unwrap();
        encoder.finish().unwrap()
    };
    let plain = [&base[..50_000], &[1, 0, 0xd0, 0x86, 3]].concat();
    let plain = &plain[..good.groups[0].original_len as usize];

    let cannot = "cannot be decompressed";
    assert!(
        with(&|b| {
            b.data.truncate(head);
            b.data.extend(frame(&plain[..99], 20));
            b.data.extend(frame(&plain[99..], 20));
        })
        .contains(cannot)
    );
    assert!(
        with(&|b| {
            b.data.truncate(head);
            b.data.extend(frame(plain, 28));
        })
        .contains(cannot)
    );
    // A window for the whole group, or not every decoder can read the frame
    assert!(
        with(&|b| {
            b.data.truncate(head);
            b.data.extend(frame(plain, 15));
        })
        .contains(cannot)
    );
    let mut same = good.clone();
    same.groups[0].data.truncate(head);
    same.groups[0].data.extend(frame(plain, 16));
    assert!(try_apply(&same.write(), &base).unwrap() == base[..50_000]);
    assert!(with(&|b| b.data.truncate(b.data.len() - 1)).contains(cannot));
    assert!(with(&|b| b.data.push(0)).contains(cannot));
    assert!(with(&|b| b.codec = Codec::Stored).contains(cannot));

    assert!(with(&|b| b.original_len += 1).contains("lengths of a group"));
    assert!(with(&|b| b.data[3] ^= 1).contains("lengths of a group"));
    assert!(with(&|b| b.data[head - 1] = 0).contains("lengths of a group"));
    assert!(with(&|b| b.data[0] = 1).contains("invalid place"));
    assert!(with(&|b| b.data[1] = 2).contains("invalid place"));
    assert!(with(&|b| b.original_len = 0).contains("block"));
    assert!(with(&|b| b.data.resize(50_005 + 129, 0)).contains("block"));

    let mut small = good.clone();
    small.header.max_content = 49_999;
    assert!(error(&small, &base).contains("a group is too large"));
    let mut short = good.clone();
    short.header.original_size = 49_999;
    assert!(error(&short, &base).contains("more data than announced"));
    let mut wrong = good.clone();
    wrong.sha256[0] ^= 1;
    assert!(error(&wrong, &base).contains("does not match"));
}

#[test]
fn a_patch_starts_with_its_base_block() {
    let base = vec![1; 100];
    let patch = Patch::new(&base, &base, &[], &[(0..0, &[], vec![copy(0, 100)])]);
    let mut none = patch.clone();
    none.list.clear();
    for result in [try_unpack(&none.write()), try_apply(&none.write(), &base)] {
        assert!(result.unwrap_err().to_string().contains("not named"));
    }
    let list = |list: &[u8]| Block::compress(BlockKind::Base, list, 1).unwrap();
    let mut twice = patch.clone();
    twice.groups.insert(0, list(&patch.list));
    twice.output_lens.insert(0, 0);
    twice.entry_points = vec![0, 1];
    assert!(error(&twice, &base).contains("does not belong here"));

    // A lane block of a normal file
    let mut lane = patch.clone();
    lane.groups[0] = Block::compress(BlockKind::Lane(0), b"abc", 1).unwrap();
    assert!(error(&lane, &base).contains("does not belong here"));

    let mut empty = patch.clone();
    empty.list = encode_segments(&BaseId { size: 0, ..id(b"") }, &[]);
    assert!(error(&empty, &base).contains("is empty"));
}

#[test]
fn unknown_blocks_after_the_header_are_skipped() {
    let base = vec![1; 100];
    let patch = Patch::new(&base, &base, &[], &[(0..0, &[], vec![copy(0, 100)])]);
    let most = limits::SKIPPABLE - 2 * 24;
    let extra = [skippable(128, 100), skippable(255, most - 100)];
    assert!(try_apply(&patch.write_with(&extra), &base).unwrap() == base);
    let extra = [skippable(128, 100), skippable(255, most - 99)];
    let result = try_apply(&patch.write_with(&extra), &base);
    assert!(result.unwrap_err().to_string().contains("too large"));

    let mut late = Patch::new(&base, &base, &[], &[(0..0, &[], vec![copy(0, 100)])]);
    late.groups.push(skippable(200, 5));
    late.output_lens.push(0);
    late.entry_points = vec![0, 1];
    assert!(error(&late, &base).contains("does not belong here"));
}

#[test]
fn the_window_of_a_png_is_used() {
    let old = png(200, 200, 5000);
    let start = find(&old, b"IDAT") - 4;
    let end = find(&old, b"IEND") - 4;
    let path = [Step {
        png: true,
        ..step(start, end - start)
    }];
    let rows = 200 * 601;
    let mut source = &old[..];
    let segments = [part(&path, 0, rows)];
    let mut windows = airone_core::testing::Windows::new(&mut source, segments.to_vec());
    let new = windows.get(0..1, &mut || Ok(())).unwrap().to_vec();
    let ops = vec![raw(new.len())];
    let patch = Patch::new(&old, &new, &segments, &[(0..1, &[(0, &new)], ops)]);
    assert!(try_apply(&patch.write(), &old).unwrap() == new);
}

fn add(lane: u8, from: usize, len: usize) -> Op {
    Op::Add { lane, from, len }
}

/// What an ADD needs in its lane.
fn minus(new: &[u8], old: &[u8]) -> Vec<u8> {
    let pairs = new.iter().zip(old);
    pairs.map(|(new, old)| new.wrapping_sub(*old)).collect()
}

#[test]
fn additions_change_the_window() {
    let base = Random(6).bytes(10_000);
    let window = [bytes(1000, 500), bytes(4000, 500)];
    let content = [&base[1000..1500], &base[4000..4500]].concat();
    let new = Random(7).bytes(1100);
    let lane_5 = [
        minus(&new[..200], &content[800..]),
        minus(&new[300..1100], &content[100..900]),
    ];
    let ops = vec![add(5, 800, 200), raw(100), add(5, 100, 800)];
    let lanes = [(0, &new[200..300]), (5, &lane_5.concat())];
    let patch = Patch::new(&base, &new, &window, &[(0..2, &lanes, ops)]);
    assert!(try_apply(&patch.write(), &base).unwrap() == new);
}

/// Turns the start of the only stream of `group` into an ADD. No other operation uses
/// its lane.
fn add_inside(group: &mut Group, window: &[u8], from: usize) -> bool {
    let stream = group.ops.iter_mut().find_map(|op| match op {
        Op::Deflate(d) => Some(d),
        _ => None,
    });
    let Some(d) = stream else {
        return false;
    };
    let Content::Lane(lane) = d.content else {
        panic!("already nested");
    };
    let content = std::mem::take(&mut group.lanes[usize::from(lane)]);
    assert_eq!(content.len(), d.content_len);
    let len = 1000;
    group.lanes[usize::from(lane)] = content[len..].to_vec();
    group.lanes[4] = minus(&content[..len], &window[from..]);
    let rest = Op::Raw {
        lane,
        len: content.len() - len,
    };
    d.content = Content::Nested(vec![add(4, from, len), rest]);
    true
}

#[test]
fn additions_inside_streams() {
    let base = Random(8).text(50_000);
    for (new, least) in [(gzip(&base[7..]), 1), (gzip(&base.repeat(1200)), 2)] {
        let (mut patch, mut groups) = convert(&base, &new);
        let (mut streams, mut entry_point) = (0, 0);
        for (i, group) in groups.iter_mut().enumerate() {
            let part = group.ops[0].long_part();
            if !matches!(part, Some(Part::Middle | Part::Last)) {
                entry_point = i as u64;
            }
            patch.entry_points.push(entry_point);
            if add_inside(group, &base, 500 + i) {
                streams += 1;
                patch.groups[i] = encode_group(group, 0..1, &base, 9).unwrap();
            }
        }
        assert!(streams >= least, "{streams}");
        assert!(try_apply(&patch.write(), &base).unwrap() == new);
    }
}

#[test]
fn additions_have_rules() {
    let base = vec![7; 1000];
    let window = [bytes(100, 300)];
    let one = |ops: Vec<Op>, len: usize| {
        let lanes = [(0, &vec![1; len][..])];
        let mut patch = Patch::new(&base, b"", &window, &[(0..1, &lanes, ops)]);
        patch.header.original_size = u64::MAX;
        error(&patch, &base)
    };
    let good = one(vec![add(0, 0, 300)], 300);
    assert!(good.contains("less data than announced"), "{good}");
    for op in [
        add(0, 0, 0),
        add(0, 0, 301),
        add(0, 300, 1),
        add(0, usize::MAX, 1),
    ] {
        assert!(one(vec![op], 301).contains("outside of the window"));
    }
    assert!(one(vec![add(6, 0, 1)], 1).contains("unknown lane"));
    assert!(one(vec![add(0, 0, 2)], 1).contains("does not match its content"));

    let stream = |part, content| Deflate {
        adler: false,
        part,
        content_len: 5,
        correction_len: 0,
        stream_len: 10,
        content,
    };
    let inner = stream(Part::Whole, Content::Lane(0));
    let inner = Deflate {
        stream_len: 5,
        ..inner
    };
    let long = stream(Part::First, Content::Nested(vec![Op::Deflate(inner)]));
    assert!(one(vec![Op::Deflate(long)], 5).contains("streams inside"));
    let png = Op::Png {
        zlib_header: [0x78, 0x9c],
        chunks: vec![16],
        stream: Deflate {
            adler: true,
            ..stream(Part::Whole, Content::Nested(vec![add(0, 0, 5)]))
        },
    };
    assert!(one(vec![png], 5).contains("invalid PNG"));

    // The operations inside of a fourth stream would have depth 5
    let around = |content| Content::Nested(vec![Op::Deflate(stream(Part::Whole, content))]);
    let three = |content| {
        let Content::Nested(ops) = around(around(around(content))) else {
            unreachable!()
        };
        one(ops, 5)
    };
    let too_deep = "nested too deeply";
    assert!(!three(Content::Nested(vec![add(0, 0, 5)])).contains(too_deep));
    assert!(!three(around(Content::Lane(0))).contains(too_deep));
    assert!(three(around(Content::Nested(vec![add(0, 0, 5)]))).contains(too_deep));
    assert!(three(around(Content::Nested(vec![raw(5)]))).contains(too_deep));

    // Not in files without a base
    let plain = Block::compress(BlockKind::Lane(0), &[1; 5], 1).unwrap();
    let recipe = airone_core::testing::encode(&[add(0, 0, 5)]);
    let recipe = Block::compress(BlockKind::Recipe, &recipe, 1).unwrap();
    let result = Group::from_blocks(&[plain, recipe]);
    let error = result.err().unwrap().to_string();
    assert!(error.contains("unknown operation"), "{error}");
}
