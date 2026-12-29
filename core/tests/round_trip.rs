mod common;

use std::io::{self, Read};

use airone_core::{Error, Mode, pack};
use common::*;

#[test]
fn files_without_streams() {
    let mut random = Random(1);
    for len in [0, 1, 2, 31, 4 * MIB - 1, 4 * MIB, 4 * MIB + 1, 70 * MIB] {
        let data = random.bytes(len);
        let (packed, _) = round_trip(&data);
        assert!(
            packed.len() < len + 2000,
            "{len} bytes became {}",
            packed.len()
        );
    }
}

#[test]
fn gzip_becomes_smaller() {
    let data = gzip(&Random(2).text(300_000));
    let (packed, info) = round_trip(&data);
    assert!(packed.len() * 10 < data.len() * 9);
    assert_eq!(info.lanes[1].0, 300_000);
}

#[test]
fn zip_members_share_their_content() {
    let text = Random(3).text(60_000);
    let names: Vec<_> = (0..20).map(|i| format!("{i}.xml")).collect();
    let members: Vec<_> = names.iter().map(|name| (&name[..], &text[..])).collect();
    let data = zip(&members);
    let (packed, info) = round_trip(&data);
    assert!(packed.len() * 10 < data.len());
    assert_eq!(info.lanes[2].0, 20 * 60_000);
}

#[test]
fn seventy_thousand_members() {
    let mut random = Random(4);
    let texts: Vec<_> = (0..70_000).map(|_| random.text(90)).collect();
    let members: Vec<_> = texts.iter().map(|text| ("a", &text[..])).collect();
    let (_, info) = round_trip(&zip(&members));
    assert!(info.groups > 1);
}

#[test]
fn nested_deeper_than_the_limit() {
    let mut data = Random(5).text(50_000);
    for _ in 0..7 {
        let noise = Random(6).bytes(500);
        data = zip(&[("inner.zip", &data), ("noise", &noise)]);
    }
    let (_, info) = round_trip(&data);
    assert!(info.lanes[5].0 > 0);
}

#[test]
fn images_inside_a_zip() {
    let png = png(200, 150, 1000);
    let data = zip(&[
        ("a.jpg", JPEG),
        ("b.jpg", PROGRESSIVE_JPEG),
        ("c.png", &png),
    ]);
    let (packed, info) = round_trip(&data);
    assert!(info.lanes[6].0 > 0, "no JPEG was unwrapped");
    assert_eq!(info.lanes[4].0, 150 * (200 * 3 + 1));
    assert!(packed.len() < data.len());
}

#[test]
fn jpeg_files() {
    for jpeg in [JPEG, PROGRESSIVE_JPEG] {
        let (packed, info) = round_trip(jpeg);
        assert!(info.lanes[6].0 > 0);
        assert!(packed.len() * 100 < jpeg.len() * 93);
        round_trip(&[jpeg, b"text after the image"].concat());
        round_trip(&jpeg[..jpeg.len() / 2]);
    }
}

#[test]
fn damaged_png_is_kept_as_it_is() {
    let good = png(100, 100, 300);
    let mut random = Random(7);
    for _ in 0..50 {
        let mut bad = good.clone();
        let at = random.below(bad.len());
        bad[at] ^= 1 << random.below(8);
        round_trip(&[b"PK\x03\x04", &bad[..]].concat());
    }
}

#[test]
fn pdf_streams() {
    let text = Random(8).text(40_000);
    let good = zlib(&text);
    let mut wrong_adler = good.clone();
    *wrong_adler.last_mut().unwrap() ^= 1;
    let no_adler = good[..good.len() - 4].to_vec();
    let cut = good[..good.len() / 2].to_vec();
    let damaged = [&good[..100], &[0xff; 100], &good[200..]].concat();
    let data = pdf(&[good, wrong_adler, no_adler, JPEG.to_vec(), cut, damaged]);
    let (_, info) = round_trip(&data);
    assert!(info.lanes[1].0 >= 3 * 40_000);
    assert!(info.lanes[6].0 > 0);
}

#[test]
fn cut_off_anywhere() {
    let data = zip(&[("a.xml", &Random(9).text(700)), ("b", &gzip(b"small"))]);
    for end in 0..data.len() {
        round_trip(&data[..end]);
    }
}

#[test]
fn long_streams() {
    let text = Random(10).text(60 * MIB);
    let data = gzip(&text);
    let (packed, info) = round_trip(&data);
    assert!(info.groups >= 3);
    assert!(info.lanes[1].0 >= 60 * MIB as u64);
    assert!(packed.len() * 10 < data.len() * 9);

    // The end is missing, and data follows that does not belong to the stream
    round_trip(&data[..data.len() * 2 / 3]);
    let mut damaged = data;
    let middle = damaged.len() * 2 / 3;
    damaged[middle..middle + 1000].fill(0xff);
    round_trip(&damaged);

    // With an Adler-32 at the end
    let (_, info) = round_trip(&pdf(&[zlib(&text[..40 * MIB]), zlib(&text[..1000])]));
    assert!(info.lanes[1].0 >= 40 * MIB as u64);
}

/// The beginning of a stream does not show every kind of match that follows.
#[test]
fn long_streams_that_change() {
    let mut random = Random(18);
    let words: Vec<_> = (0..5000)
        .map(|_| {
            let len = 2 + random.below(8);
            let mut word = random.bytes(len);
            word.iter_mut().for_each(|b| *b = b'a' + *b % 26);
            word.push(b' ');
            word
        })
        .collect();
    let mut short_matches = Vec::new();
    while short_matches.len() < 40 * MIB {
        short_matches.extend(&words[random.below(5000)]);
    }
    let zeros_first = [vec![0; 30 * MIB], random.text(20 * MIB)].concat();
    for data in [short_matches, zeros_first] {
        let (_, info) = round_trip(&gzip(&data));
        let unwrapped: u64 = info.lanes[1..6].iter().map(|lane| lane.0).sum();
        assert!(unwrapped >= data.len() as u64, "{unwrapped} bytes");
    }
}

/// Repetitions of two letters that DEFLATE finds and zstd does not.
fn far_repetitions(random: &mut Random, len: usize) -> Vec<u8> {
    let mut data: Vec<_> = (0..32_000).map(|_| b"ab"[random.below(2)]).collect();
    while data.len() < len {
        let start = data.len() - 28_000 - random.below(4000);
        data.extend_from_within(start..start + 55 + random.below(10));
    }
    data
}

fn gzip_best(data: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    io::Write::write_all(&mut encoder, data).unwrap();
    encoder.finish().unwrap()
}

/// A pattern longer than one byte gives only long matches, others follow.
#[test]
fn long_streams_that_start_with_a_pattern() {
    let mut data = b"\xff\0".repeat(24 * MIB);
    data.extend(Random(20).text(20 * MIB));
    let (_, info) = round_trip(&gzip(&data));
    let unwrapped: u64 = info.lanes[1..6].iter().map(|lane| lane.0).sum();
    assert!(unwrapped >= data.len() as u64, "{unwrapped} bytes");
}

#[test]
fn small_streams_that_would_get_larger() {
    let data = gzip_best(&far_repetitions(&mut Random(21), 120_000)).repeat(300);
    let (packed, _) = round_trip(&data);
    assert!(packed.len() < data.len());
}

/// Programs that write a log often flush after every line, which adds an empty block.
#[test]
fn logs_that_are_flushed_after_every_line() {
    let mut random = Random(23);
    let mut writer = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut len = 0;
    for line in 0..20_000 {
        let line = format!("{line:06} value={:05} ok\n", random.below(100_000));
        len += line.len();
        io::Write::write_all(&mut writer, line.as_bytes()).unwrap();
        io::Write::flush(&mut writer).unwrap();
    }
    let (_, info) = round_trip(&writer.finish().unwrap());
    let unwrapped: u64 = info.lanes[1..6].iter().map(|lane| lane.0).sum();
    assert!(unwrapped >= len as u64, "{unwrapped} of {len} bytes");
}

#[test]
fn long_stream_without_compression() {
    let noise = Random(17).bytes(70 * MIB);
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::none());
    std::io::Write::write_all(&mut encoder, &noise).unwrap();
    round_trip(&encoder.finish().unwrap());
}

#[test]
fn many_large_streams() {
    let mut random = Random(11);
    let texts: Vec<_> = (0..8).map(|i| random.text((5 + i) * MIB)).collect();
    let mut members: Vec<_> = texts.iter().map(|text| ("a.txt", &text[..])).collect();
    let noise = random.bytes(30 * MIB);
    members.insert(3, ("noise", &noise));
    let (_, info) = round_trip(&zip(&members));
    let plain: usize = texts.iter().map(Vec::len).sum();
    assert!(
        info.lanes[1].0 >= plain as u64,
        "not every member was unwrapped"
    );
}

#[test]
fn zip_bomb_stays_small() {
    let zeros = vec![0; 200 * MIB];
    let (packed, _) = round_trip(&gzip(&zeros));
    assert!(packed.len() < MIB);
}

#[test]
fn the_same_input_gives_the_same_file() {
    let data = zip(&[("a.jpg", JPEG), ("b.xml", &Random(12).text(500_000))]);
    for mode in [Mode::Standard, Mode::Small] {
        let first = try_pack(&data, mode).unwrap();
        assert!(first == try_pack(&data, mode).unwrap());
        assert!(try_unpack(&first).unwrap() == data);
    }
}

#[test]
fn a_source_that_changes_is_an_error() {
    let data = Random(13).bytes(1000);
    for size in [0, 999, 1001] {
        let result = pack(
            &mut &data[..],
            size,
            &mut Vec::new(),
            Mode::Standard,
            &mut |_| Ok(()),
        );
        assert!(matches!(result, Err(Error::SourceChanged)));
    }
}

#[test]
fn slow_sources_and_errors() {
    struct Slow<'a>(&'a [u8]);
    impl Read for Slow<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let len = buf.len().min(7);
            self.0.read(&mut buf[..len])
        }
    }
    let data = zip(&[("a.xml", &Random(14).text(50_000))]);
    let mut packed = Vec::new();
    let size = data.len() as u64;
    pack(
        &mut Slow(&data),
        size,
        &mut packed,
        Mode::Standard,
        &mut |_| Ok(()),
    )
    .unwrap();
    assert!(packed == try_pack(&data, Mode::Standard).unwrap());

    let stop = &mut |_| Err(Error::Io(io::ErrorKind::Interrupted.into()));
    let result = pack(&mut &data[..], size, &mut Vec::new(), Mode::Standard, stop);
    assert!(matches!(result, Err(Error::Io(_))));
}

#[test]
fn archives_inside_an_archive_are_unwrapped() {
    let mut random = Random(15);
    let texts: Vec<_> = (0..12).map(|_| random.text(5 * MIB)).collect();
    let inner: Vec<_> = texts.iter().map(|text| zip(&[("a.txt", text)])).collect();
    let members: Vec<_> = inner.iter().map(|data| ("inner.zip", &data[..])).collect();
    let (_, info) = round_trip(&zip(&members));
    assert!(info.lanes[1].0 >= 60 * MIB as u64);
}

#[test]
fn many_small_files_inside_an_archive_are_judged_together() {
    let mut random = Random(16);
    let files: Vec<_> = (0..3000).map(|_| random.text(300)).collect();
    let members: Vec<_> = files.iter().map(|file| ("a.txt", &file[..])).collect();
    let inner = zip(&members);
    let alone = round_trip(&inner).0.len();
    let nested = round_trip(&zip(&[("inner.zip", &inner)])).0.len();
    assert!(nested < alone + alone / 20, "{nested} instead of {alone}");
}

/// Everything here looks like the start of many streams that share one long end. Without
/// limits, each of these small files takes minutes or hours.
#[test]
fn files_made_to_waste_time() {
    let gzip_header = b"\x1f\x8b\x08\0\0\0\0\0\0\x03";
    let names = b"\x1f\x8b\x08\x18abcdef".repeat(2 * MIB);
    let images = [
        b"\xff\xd8\xff\xe0\0\x04".repeat(100_000),
        b"\xff\xd8\xff\xda\0\x02".to_vec(),
        vec![0; 10 * MIB],
    ]
    .concat();
    // Every header is hidden in a stored block of the stream before it
    let member = [&gzip_header[..], b"\0\x0a\0\xf5\xff"].concat();
    let empty_blocks = [
        &member.repeat(10_000)[..],
        gzip_header,
        &[0, 0, 0, 0xff, 0xff].repeat(MIB),
        &[7; 100],
    ]
    .concat();
    let small_empty_blocks = [&gzip_header[..], &EMPTY_BLOCKS.repeat(6 * MIB), &[3, 0]].concat();
    for (name, data) in [
        ("names", names),
        ("images", images),
        ("empty blocks", empty_blocks),
        ("small empty blocks", small_empty_blocks),
        (
            "false headers",
            [&gzip_header[..], &[7]].concat().repeat(MIB),
        ),
        (
            "empty members",
            [&gzip_header[..], &[3, 0]].concat().repeat(MIB),
        ),
    ] {
        for data in [gzip(&data), [gzip_header, &data[..]].concat()] {
            let start = std::time::Instant::now();
            round_trip(&data);
            let seconds = start.elapsed().as_secs();
            println!("{name}: {seconds} s");
            assert!(seconds < 60, "{name}: {seconds} s");
        }
    }
}
