//! Patches that are damaged, or written to do harm.

mod common;

use std::{
    io::Read,
    time::{Duration, Instant},
};

use airone_core::{
    Mode,
    testing::{
        Block, BlockKind, Codec, GroupEntry, Header, Op, PatchHead, Windows, encode_segments,
        parse_segments, write_footer,
    },
};
use common::*;
use sha2::{Digest, Sha256};

#[test]
fn every_changed_bit_is_noticed() {
    let mut random = Random(3);
    let text = random.text(900);
    let base = zip(&[("a.xml", &text)]);
    let new = zip(&[("a.xml", &[&text[..400], b"new", &text[450..]].concat())]);
    let patch = try_diff(&base, &new, Mode::Standard).unwrap();
    assert!(patch.len() < 400, "{}", patch.len());
    for at in 0..patch.len() {
        for bit in 0..8 {
            let mut bad = patch.clone();
            bad[at] ^= 1 << bit;
            assert!(try_apply(&bad, &base).is_err(), "byte {at}, bit {bit}");
        }
    }
    for end in 0..patch.len() {
        assert!(try_apply(&patch[..end], &base).is_err(), "cut off at {end}");
    }
    assert!(try_apply(&[&patch[..], b"\0"].concat(), &base).is_err());
    assert!(try_apply(&[&patch[..], &patch].concat(), &base).is_err());
}

/// A patch with one group in the form that a hostile writer would edit before adding
/// valid hashes. Nothing in it is compressed.
#[derive(Clone)]
struct Parts {
    header: Header,
    list: Vec<u8>,
    numbers: Vec<u8>,
    lanes: Vec<u8>,
    recipe: Vec<u8>,
    sha256: [u8; 32],
}

fn varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 0x80 {
        out.push(n as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

impl Parts {
    /// Also returns the operations and the number of levels of the segments.
    fn read(patch: &[u8], base: &[u8], new: &[u8]) -> (Self, Vec<Op>, usize) {
        let mut src = patch;
        let header = Header::read(&mut src).unwrap();
        let list = Block::read(&mut src).unwrap().decompress().unwrap();
        let block = Block::read(&mut src).unwrap();
        assert!(Block::read(&mut src).unwrap().kind == BlockKind::Footer);

        let (_, segments) = parse_segments(&list).unwrap();
        let levels = segments.iter().map(|s| s.path.len()).max().unwrap();
        let mut source = base;
        let mut windows = Windows::new(&mut source, segments);
        let (head, frame) = PatchHead::read(&block).unwrap();
        let window = windows.get(head.segments.clone(), &mut || Ok(())).unwrap();
        let ops = head
            .decode(block.codec, frame, window, base.len() as u64)
            .unwrap()
            .ops;

        assert!(block.codec == Codec::Zstd);
        let mut decoder = zstd::stream::Decoder::with_ref_prefix(frame, window).unwrap();
        decoder.window_log_max(27).unwrap();
        let mut lanes = Vec::new();
        decoder.read_to_end(&mut lanes).unwrap();
        let recipe = lanes.split_off(head.content_len());
        assert_eq!(recipe.len(), head.recipe_len);
        let numbers = block.data[..block.data.len() - frame.len()].to_vec();
        let parts = Self {
            header,
            list,
            numbers,
            lanes,
            recipe,
            sha256: Sha256::digest(new).into(),
        };
        (parts, ops, levels)
    }

    fn write(&self) -> Vec<u8> {
        let mut out = self.header.to_bytes().to_vec();
        let list = Block::compress(BlockKind::Base, &self.list, 1).unwrap();
        list.write(&mut out).unwrap();
        let entry = GroupEntry {
            position: out.len() as u64,
            output_position: 0,
            output_len: self.header.original_size,
            entry_point: 0,
        };
        let block = Block {
            kind: BlockKind::PatchGroup,
            codec: Codec::Stored,
            original_len: (self.lanes.len() + self.recipe.len()) as u32,
            data: [&self.numbers[..], &self.lanes, &self.recipe].concat(),
        };
        block.write(&mut out).unwrap();
        let position = out.len() as u64;
        write_footer(&mut out, position, &[entry], &self.sha256).unwrap();
        out
    }

    fn edit(&mut self, random: &mut Random) {
        let recipe_len = self.recipe.len();
        let (list, numbers) = (&mut self.list, &mut self.numbers);
        match random.below(8) {
            0..3 => change(&mut self.recipe, 0, random),
            // Behind the size and hash of the base file
            3..6 => change(list, 40, random),
            6 => change(numbers, 0, random),
            _ => change(&mut self.lanes, 0, random),
        }
        // The last number is the length of the recipe
        if self.recipe.len() != recipe_len && random.below(10) > 0 {
            let mut old = Vec::new();
            varint(recipe_len as u64, &mut old);
            if numbers.ends_with(&old) {
                numbers.truncate(numbers.len() - old.len());
                varint(self.recipe.len() as u64, numbers);
            }
        }
    }
}

fn change(data: &mut Vec<u8>, start: usize, random: &mut Random) {
    if data.len() <= start {
        return;
    }
    let at = start + random.below(data.len() - start);
    match random.below(5) {
        0 => data[at] ^= 1 << random.below(8),
        1 => data[at] = [0, 1, 0x7f, 0x80, 0xff][random.below(5)],
        2 => data.insert(at, random.next() as u8),
        3 => drop(data.remove(at)),
        _ => {
            let end = (at + 1 + random.below(8)).min(data.len());
            data[at..end].fill_with(|| random.next() as u8);
        }
    }
}

#[test]
fn edited_patches_with_valid_hashes_never_crash() {
    let (base, new) = all_kinds();
    let patch = try_diff(&base, &new, Mode::Standard).unwrap();
    let (parts, ops, levels) = Parts::read(&patch, &base, &new);
    // The test itself must be right: unedited parts give a valid patch
    assert!(try_apply(&parts.write(), &base).unwrap() == new);
    let expected = (1..=6).collect();
    assert_eq!(
        codes(&ops),
        expected,
        "the sample does not cover everything"
    );
    assert!(levels >= 2, "{levels}");

    std::thread::scope(|scope| {
        for thread in 0..4 {
            let (parts, base, new) = (&parts, &base, &new);
            scope.spawn(move || {
                let mut random = Random(200 + thread);
                let mut accepted = 0;
                for _ in 0..5000 {
                    let mut bad = parts.clone();
                    for _ in 0..1 + random.below(3) {
                        bad.edit(&mut random);
                    }
                    let start = Instant::now();
                    if let Ok(restored) = try_apply(&bad.write(), base) {
                        assert!(restored == *new);
                        accepted += 1;
                    }
                    assert!(start.elapsed() < Duration::from_secs(5));
                }
                assert!(accepted < 1000, "the edits have no effect: {accepted}");
            });
        }
    });
}

/// Without a limit this small patch would write 2.6 TB.
#[test]
fn a_patch_cannot_copy_without_end() {
    let base = vec![9; 10_000_000];
    let ops = vec![
        Op::Copy {
            from: 0,
            len: base.len() as u64
        };
        1 << 18
    ];
    let mut patch = Patch::new(&base, b"", &[], &[(0..0, &[], ops)]);
    patch.header.original_size = (base.len() as u64) << 18;
    let file = patch.write();
    assert!(file.len() < 2000, "{}", file.len());
    let mut out = Vec::new();
    let error = apply_to(&file, &mut &base[..], &mut out).unwrap_err();
    assert!(error.to_string().contains("copies too much"), "{error}");
    assert!(out.is_empty());
}

/// Many segments at the end of a stream, each in turn with another one, so that the
/// stream has to be read again every time.
#[test]
fn a_patch_cannot_read_the_base_without_end() {
    let stream = deflate(&vec![0; 4 * MIB]);
    let base = stream.repeat(2);
    let parts: Vec<_> = (0..20_000)
        .map(|i| {
            let path = [step(i % 2 * stream.len(), stream.len())];
            part(&path, 4 * MIB as u64 - 1, 1)
        })
        .collect();
    let mut patch = Patch::new(&base, b"", &[], &[]);
    patch.list = encode_segments(&id(&base), &parts);
    let recipe = [1, 0, 1];
    let mut numbers = Vec::new();
    for n in [0, parts.len() as u64, 1, 0, 0, 0, 0, 0, 0, 0, 3] {
        varint(n, &mut numbers);
    }
    patch.groups.push(Block {
        kind: BlockKind::PatchGroup,
        codec: Codec::Stored,
        original_len: 4,
        data: [&numbers[..], b"x", &recipe].concat(),
    });
    patch.output_lens.push(1);
    patch.header.original_size = 1;
    let start = Instant::now();
    let error = try_apply(&patch.write(), &base).unwrap_err().to_string();
    assert!(error.contains("work"), "{error}");
    assert!(start.elapsed() < Duration::from_secs(5));
}
