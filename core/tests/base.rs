//! Reading parts of a base file.

mod common;

use airone_core::{
    limits,
    testing::{Segment, Step, Windows, encode_segments, parse_segments},
};
use common::*;

/// The content of all segments in one window, and the work for it.
fn read(base: &[u8], segments: &[Segment]) -> airone_core::Result<(Vec<u8>, u64)> {
    let mut source = base;
    let mut windows = Windows::new(&mut source, segments.to_vec());
    let window = windows.get(0..segments.len(), &mut || Ok(()))?.to_vec();
    Ok((window, windows.work()))
}

fn error(base: &[u8], segments: &[Segment]) -> String {
    read(base, segments).unwrap_err().to_string()
}

const BLOCK: u64 = limits::WORK_PER_BLOCK;

/// One DEFLATE block without compression.
fn stored(data: &[u8], last: bool) -> Vec<u8> {
    let len = data.len() as u16;
    let mut out = vec![u8::from(last)];
    out.extend(len.to_le_bytes());
    out.extend((!len).to_le_bytes());
    out.extend(data);
    out
}

#[test]
fn every_kind_of_part_is_read() {
    let mut random = Random(1);
    let text = random.text(300_000);
    let inner = deflate(&text);
    let middle = [b"before", &inner[..], b"after"].concat();
    let outer = deflate(&middle);
    let base = [&b"raw bytes"[..], &outer, b"end"].concat();

    let outside = step(9, outer.len());
    let inside = step(6, inner.len());
    let segments = [
        bytes(4, 5),
        part(&[outside], 0, 6),
        part(&[outside, inside], 1000, 200_000),
        part(&[outside, inside], 250_000, 50_000),
        bytes(9 + outer.len() as u64, 3),
    ];
    let expected = [
        &b"bytes"[..],
        b"before",
        &text[1000..201_000],
        &text[250_000..],
        b"end",
    ]
    .concat();
    assert!(read(&base, &segments).unwrap().0 == expected);
}

#[test]
fn png_chunks_are_joined() {
    let png = png(60, 50, 100);
    let start = find(&png, b"IDAT") - 4;
    let end = find(&png, b"IEND") - 4;
    let step = Step {
        png: true,
        ..step(start, end - start)
    };
    let rows = 50 * (1 + 60 * 3);
    let (window, work) = read(&png, &[part(&[step], 0, rows)]).unwrap();
    assert_eq!(window[..4], [1, 0, 0, 0]);
    assert_eq!(window.len() as u64, rows);
    let chunks = png.windows(4).filter(|w| w == b"IDAT").count() as u64;
    assert!(chunks > 3);
    assert_eq!(work, rows + BLOCK * (chunks + 1));

    // The zlib header alone in two chunks, and an empty chunk
    let chunk = |data: &[u8]| {
        let len = (data.len() as u32).to_be_bytes();
        [&len[..], b"IDAT", data, b"crc!"].concat()
    };
    let stream = zlib(b"tiny");
    let parts = [
        &stream[..1],
        &stream[1..2],
        &[],
        &stream[2..5],
        &stream[5..],
    ];
    let base = parts.map(chunk).concat();
    let step = Step {
        at: 0,
        len: base.len() as u64,
        png: true,
    };
    assert_eq!(read(&base, &[part(&[step], 1, 3)]).unwrap().0, b"iny");

    for bad in [
        Step {
            len: step.len - 1,
            ..step
        },
        Step { len: 11, ..step },
        Step {
            at: 1,
            len: step.len - 1,
            ..step
        },
    ] {
        assert!(error(&base, &[part(&[bad], 0, 1)]).contains("invalid PNG chunks"));
    }
    let short = chunk(b"x");
    let step = Step {
        len: short.len() as u64,
        ..step
    };
    assert!(error(&short, &[part(&[step], 0, 1)]).contains("too short"));
}

#[test]
fn a_moving_window_has_the_same_content() {
    let mut random = Random(2);
    let text = random.text(100_000);
    let stream = deflate(&text);
    let base = [&stream[..], &text].concat();
    let whole = step(0, stream.len());
    let segments: Vec<_> = (0..40)
        .map(|i| {
            let (from, len) = (random.below(90_000) as u64, 1 + random.below(9000) as u64);
            if i % 3 == 0 {
                bytes(from, len)
            } else {
                part(&[whole], from, len)
            }
        })
        .collect();
    let (all, _) = read(&base, &segments).unwrap();
    let end = |i: usize| segments[..i].iter().map(|s| s.len as usize).sum::<usize>();
    let mut source = &base[..];
    let mut windows = Windows::new(&mut source, segments.clone());
    let ranges = [0..0, 0..3, 2..3, 3..9, 9..9, 12..12, 14..30, 14..30, 29..40];
    for range in ranges {
        let window = windows.get(range.clone(), &mut || Ok(())).unwrap();
        assert!(
            window == &all[end(range.start)..end(range.end)],
            "{range:?}"
        );
    }
    let mut check = |range| windows.get(range, &mut || Ok(())).unwrap_err().to_string();
    assert!(check(28..40).contains("invalid place"));
    assert!(check(29..39).contains("invalid place"));
    assert!(check(29..41).contains("invalid place"));
}

/// The numbers here follow from the format, not from this implementation.
#[test]
fn work_is_counted_as_the_format_says() {
    let content = [7; 1000];
    // Blocks that end at 1000, 2000, 2000 (empty) and 3000
    let stream = [
        stored(&content, false),
        stored(&content, false),
        stored(&[], false),
        stored(&content, true),
    ]
    .concat();
    let around = deflate(&stream);
    let base = [&stream[..], &around].concat();
    let direct = step(0, stream.len());
    let nested = [step(stream.len(), around.len()), direct];
    let work = |segments: &[Segment]| read(&base, segments).unwrap().1;

    assert_eq!(work(&[bytes(0, 100), bytes(0, 100)]), 200);
    assert_eq!(work(&[part(&[direct], 0, 1000)]), 1000 + BLOCK);
    assert_eq!(work(&[part(&[direct], 990, 10)]), 1000 + BLOCK);
    assert_eq!(work(&[part(&[direct], 1000, 1)]), 1001 + 2 * BLOCK);
    assert_eq!(work(&[part(&[direct], 2000, 1)]), 2001 + 4 * BLOCK);
    let (a, b) = (part(&[direct], 0, 10), part(&[direct], 1000, 10));
    // Goes on, also after other bytes
    assert_eq!(work(&[a.clone(), b.clone()]), 1010 + 2 * BLOCK);
    assert_eq!(work(&[a.clone(), bytes(5, 7), b.clone()]), 1017 + 2 * BLOCK);
    // Jumps back
    assert_eq!(work(&[b, a]), 1010 + 2 * BLOCK + 10 + BLOCK);

    let parent = stream.len() as u64 + BLOCK;
    let (a, b) = (part(&nested, 0, 10), part(&nested, 5, 10));
    assert_eq!(work(std::slice::from_ref(&a)), parent + 10 + BLOCK);
    assert_eq!(work(&[a.clone(), b]), parent + 25 + 2 * BLOCK);
    let other = part(&[direct], 0, 10);
    assert_eq!(
        work(&[a.clone(), other, a.clone()]),
        2 * parent + 30 + 3 * BLOCK
    );
    // In the outer stream itself: that does not help to read what is inside, or the
    // other way round
    let direct = part(&nested[..1], 0, 10);
    assert_eq!(work(&[direct.clone(), a.clone()]), parent + 20 + 2 * BLOCK);
    let list = [&direct, &a, &a, &direct, &a].map(Clone::clone);
    assert_eq!(work(&list), 2 * parent + 50 + 5 * BLOCK);
}

#[test]
fn reading_can_be_stopped() {
    let mut base = EMPTY_BLOCKS.repeat(2 * MIB);
    base.extend(stored(b"x", true));
    let segments = vec![part(&[step(0, base.len())], 0, 1)];
    let mut source = &base[..];
    let mut windows = Windows::new(&mut source, segments);
    let mut calls = 0;
    let mut stop = || {
        calls += 1;
        match calls {
            5 => Err(std::io::Error::other("stop").into()),
            _ => Ok(()),
        }
    };
    let error = windows.get(0..1, &mut stop).unwrap_err().to_string();
    assert!(error.contains("stop"), "{error}");
    assert_eq!(windows.work() >> 24, 5);
}

#[test]
fn work_without_a_result_is_limited() {
    // The limit holds, and nothing takes much time without being counted
    let timed = |base: &[u8], segments: &[Segment]| {
        let started = std::time::Instant::now();
        let mut source = base;
        let mut windows = Windows::new(&mut source, segments.to_vec());
        let error = windows
            .get(0..segments.len(), &mut || Ok(()))
            .unwrap_err()
            .to_string();
        assert!(windows.work() <= limits::base_work(base.len() as u64) + (1 << 15));
        let ns_per_unit = started.elapsed().as_nanos() as f64 / windows.work() as f64;
        println!("{error}: {:?}, {ns_per_unit:.2} ns/unit", started.elapsed());
        assert!(ns_per_unit < 50.0, "{ns_per_unit}"); // 3 to 4 on an idle computer
        error
    };
    // 10 MB of empty blocks, then one byte
    let mut large = EMPTY_BLOCKS.repeat(2 * MIB);
    large.extend(stored(b"x", true));
    let whole = step(0, large.len());
    assert!(timed(&large, &[part(&[whole], 0, 1)]).contains("too much work"));

    // The same in a small file, over and over
    let mut small = EMPTY_BLOCKS.repeat(200);
    small.extend(stored(b"xy", true));
    let whole = step(0, small.len());
    let again: Vec<_> = (0..limits::SEGMENTS as u64)
        .map(|i| part(&[whole], 1 - i % 2, 1))
        .collect();
    assert!(timed(&small, &again).contains("too much work"));

    // A small file that unfolds to 16 MB of empty blocks
    let unfolded = [EMPTY_BLOCKS.repeat(3 * MIB), stored(b"x", true)].concat();
    let middle = deflate(&unfolded);
    let outer = deflate(&middle);
    let path = [
        step(0, outer.len()),
        step(0, middle.len()),
        step(0, unfolded.len()),
    ];
    assert!(timed(&outer, &[part(&path, 0, 1)]).contains("too much work"));

    // Many PNG chunks without data
    let chunks = b"\0\0\0\0IDATcrc!".repeat(MIB);
    let path = [Step {
        png: true,
        ..step(0, chunks.len())
    }];
    let again = vec![part(&path, 0, 1); 3];
    let result = timed(&chunks, &again);
    assert!(result.contains("too short"), "{result}");
}

#[test]
fn bad_streams_are_errors() {
    let stream = deflate(b"some content of a stream");
    let whole = step(0, stream.len());
    assert!(error(&stream, &[part(&[whole], 0, 25)]).contains("goes on after the end"));
    assert!(error(&stream, &[part(&[whole], 1 << 60, 1)]).contains("goes on after the end"));
    // A match right at the start, 1 byte back: fixed codes, length 3, distance 1
    let early = [3u8, 2, 0, 0, 0];
    assert!(error(&early, &[part(&[step(0, 5)], 0, 1)]).contains("not valid"));
    let cut = step(0, stream.len() - 6);
    assert!(error(&stream, &[part(&[cut], 0, 24)]).contains("not valid"));
    assert!(error(&[0xff; 9], &[part(&[step(0, 9)], 0, 1)]).contains("not valid"));
    assert!(error(&stream, &[part(&[step(1, stream.len())], 0, 1)]).contains("outside"));
    let nested = [whole, step(20, 5)];
    assert!(error(&stream, &[part(&nested, 0, 1)]).contains("outside"));

    // 65 MB around a part
    let parent = deflate(&vec![0; limits::PARENTS + 1]);
    let path = [step(0, parent.len()), step(0, 10)];
    assert!(error(&parent, &[part(&path, 0, 1)]).contains("too long"));
}

#[test]
fn a_window_is_limited() {
    let base = vec![0; 40 * MIB];
    let half = bytes(0, 32 * MIB as u64);
    let mut source = &base[..];
    let mut windows = Windows::new(&mut source, vec![half.clone(), half, bytes(0, 1)]);
    windows.get(0..2, &mut || Ok(())).unwrap();
    assert!(
        windows
            .get(0..3, &mut || Ok(()))
            .unwrap_err()
            .to_string()
            .contains("too large")
    );
}

#[test]
fn lists_come_back_and_every_rule_is_enforced() {
    let id = id(&[1; 1000]);
    let png = Step {
        png: true,
        ..step(300, 200)
    };
    let segments = vec![
        bytes(100, 50),
        part(&[step(10, 20)], 5, 1 << 20),
        part(&[step(5, 990), step(700, 1), step(3, 4), png], 0, 1),
        part(&[step(5, 990), step(0, 9)], 7, 7),
        bytes(0, 1000),
    ];
    let list = encode_segments(&id, &segments);
    assert_eq!(parse_segments(&list).unwrap(), (id, segments));
    let error = |list: &[u8]| parse_segments(list).unwrap_err().to_string();

    // The example in the format documentation
    let png = Step {
        png: true,
        ..step(40, 100)
    };
    let example = [
        part(&[png], 3, 50),
        part(&[step(200, 60), step(10, 20)], 0, 30),
        part(&[step(300, 50), step(5, 8)], 0, 9),
        bytes(10, 5),
    ];
    let expected = [
        4, 1, 0x50, 0xC9, 1, 3, 0x32, 2, 0x78, 0x78, 0x14, 0x28, 0, 0x1E, 2, 0x50, 0x64, 0x31,
        0x10, 0, 9, 0, 0x14, 5,
    ];
    assert_eq!(encode_segments(&id, &example)[40..], expected);

    for end in 0..list.len() {
        error(&list[..end]);
    }
    assert!(error(&[&list[..], &[0]].concat()).contains("extra data"));

    let deep = [step(0, 1); 5];
    let size = 1u64 << 40;
    for (expected, size, segments) in [
        ("is empty", 0, vec![]),
        ("nested too deeply", 1000, vec![part(&deep, 0, 1)]),
        ("outside", 1000, vec![bytes(1, 1000)]),
        ("outside", 1000, vec![bytes(1000, 1)]),
        ("outside", 1000, vec![bytes(0, 0)]),
        ("outside", 1000, vec![bytes(u64::MAX, 1)]),
        ("outside", 1000, vec![part(&[step(1, 1000)], 0, 1)]),
        ("outside", 1000, vec![part(&[step(1, 0)], 0, 1)]),
        ("outside", 1000, vec![part(&[step(1, 1)], 0, 0)]),
        ("outside", 1000, vec![part(&[step(1, 1)], u64::MAX, 1)]),
        ("too long", size, vec![bytes(0, limits::WINDOW as u64 + 1)]),
        ("too many", 1000, vec![bytes(0, 1); limits::SEGMENTS + 1]),
    ] {
        let list = encode_segments(&airone_core::BaseId { size, ..id }, &segments);
        assert!(
            error(&list).contains(expected),
            "{expected}: {}",
            error(&list)
        );
    }
}
