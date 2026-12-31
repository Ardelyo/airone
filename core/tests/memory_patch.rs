//! Memory for making and opening patches. Alone in its process, because it looks at the
//! memory of the whole process.
#![cfg(target_os = "linux")]

mod common;

use airone_core::{
    Mode, pack_patch,
    testing::{Block, BlockKind, Group, Op, encode_group},
};
use common::*;

/// Memory of this process in MiB: `VmHWM` is the most so far, `VmRSS` is it now.
fn memory(name: &str) -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with(name)).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<usize>()
        .unwrap()
        / 1024
}

/// The most memory that `run` needs at a time, without what is in use before.
fn peak_of(run: impl FnOnce()) -> usize {
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let before = memory("VmRSS");
    run();
    memory("VmHWM") - before
}

/// Forgets what it gets, so that the output does not count.
struct Nothing;

impl std::io::Write for Nothing {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn open(patch: &[u8], base: &[u8]) {
    let progress = &mut |_, _| Ok(());
    airone_core::unpack_patch(&mut { patch }, &mut { base }, &mut Nothing, None, progress).unwrap();
}

/// A progressive grey image without any detail: one bit for each block. Its reader has to
/// keep all coefficients.
fn empty_jpeg(width: u16, height: u16) -> Vec<u8> {
    let mut out = b"\xff\xd8\xff\xdb\0\x43\0".to_vec();
    out.extend([1; 64]);
    out.extend(b"\xff\xc2\0\x0b\x08");
    out.extend(height.to_be_bytes());
    out.extend(width.to_be_bytes());
    out.extend(b"\x01\x01\x11\0");
    for table in [0, 0x10] {
        out.extend(b"\xff\xc4\0\x14");
        out.push(table);
        // One code of one bit for symbol 0
        out.push(1);
        out.extend([0; 16]);
    }
    out.extend(b"\xff\xda\0\x08\x01\x01\0\0\0\0");
    let blocks = usize::from(width) / 8 * (usize::from(height) / 8);
    out.extend(vec![0; blocks / 8]);
    out.extend(b"\xff\xd9");
    out
}

/// The only group of a normal file.
fn group_of(new: &[u8]) -> Group {
    let file = try_pack(new, Mode::Standard).unwrap();
    let (mut src, mut blocks) = (&file[32..], Vec::new());
    loop {
        let block = Block::read(&mut src).unwrap();
        let is_last = block.kind == BlockKind::Recipe;
        blocks.push(block);
        if is_last {
            assert!(Block::read(&mut src).unwrap().kind == BlockKind::Footer);
            return Group::from_blocks(&blocks).unwrap();
        }
    }
}

#[test]
fn patches_do_not_need_much_memory() {
    let mut random = Random(50);

    // As much as one group can see and contain
    let base = random.bytes(64 * MIB);
    let mut new = base[16 * MIB..48 * MIB].to_vec();
    new.iter_mut().step_by(1000).for_each(|byte| *byte ^= 1);
    let ops = vec![Op::Raw {
        lane: 0,
        len: new.len(),
    }];
    let whole = [bytes(0, base.len() as u64)];
    let patch = Patch::new(&base, &new, &whole, &[(0..1, &[(0, &new)], ops)]).write();
    assert!(patch.len() < MIB, "{}", patch.len());
    let used = peak_of(|| open(&patch, &base));
    assert!(used <= 512, "{used} MiB for a full window");
    drop((base, new));

    // Images with 512 MiB of coefficients, and a window inside two streams
    let inner = deflate(&vec![0; 64 * MIB]);
    let mut outer = inner.clone();
    outer.resize(63 * MIB, 0);
    let base = deflate(&outer);
    let path = [step(0, base.len()), step(0, inner.len())];
    let window = [part(&path, 0, 64 * MIB as u64)];
    let heights = [3000, 3000, 2080];
    let images = heights.map(|height| empty_jpeg(16_384, height)).concat();
    let group = group_of(&images);
    let units = group.ops.iter().map(|op| match op {
        Op::Jpeg { memory_units, .. } => *memory_units,
        _ => 0,
    });
    let coefficients = units.sum::<usize>() / 16;
    assert!((500..=512).contains(&coefficients), "{coefficients} MiB");
    let mut patch = Patch::new(&base, &images, &window, &[]);
    let zeros = vec![0; 64 * MIB];
    patch
        .groups
        .push(encode_group(&group, 0..1, &zeros, 9).unwrap());
    patch.output_lens.push(images.len() as u64);
    drop((zeros, group));
    let patch = patch.write();
    let used = peak_of(|| open(&patch, &base));
    assert!(used <= 1024, "{used} MiB for images");

    // Two files of 40 MB. Six bits of every byte are random
    let mut member = |len: usize| -> Vec<u8> {
        let data = random.bytes(len);
        data.iter().map(|byte| byte & 63).collect()
    };
    let mut members: Vec<_> = (0..5).map(|_| member(21 << 19)).collect();
    let pack = |members: &[Vec<u8>]| {
        let named: Vec<_> = members.iter().map(|data| ("member", &data[..])).collect();
        zip(&named)
    };
    let base = pack(&members);
    for data in &mut members {
        data.iter_mut().step_by(700).for_each(|byte| *byte ^= 1);
        data.splice(5000..5000, *b"something new");
    }
    let new = pack(&members);
    assert!(new.len() > 40_000_000, "{}", new.len());
    drop(members);
    let mut size = 0;
    let used = peak_of(|| {
        let progress = &mut |_| Ok(());
        let summary = pack_patch(&base, &new, &mut Nothing, Mode::Standard, progress);
        size = summary.unwrap().unwrap().packed_size;
    });
    assert!(size < new.len() as u64 / 50, "{size}");
    assert!(used <= 1536, "{used} MiB for making a patch");
}
