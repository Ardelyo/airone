//! Making patches, and what comes back from them.

mod common;

use airone_core::{Mode, info, limits, pack_patch};
use common::*;

fn try_diff(base: &[u8], new: &[u8], mode: Mode) -> Option<Vec<u8>> {
    let mut patch = Vec::new();
    let mut last = 0;
    let summary = pack_patch(base, new, &mut patch, mode, &mut |done| {
        assert!(last <= done);
        last = done;
        Ok(())
    })
    .unwrap();
    match summary {
        None => {
            assert!(patch.is_empty());
            None
        }
        Some(summary) => {
            assert_eq!(summary.original_size, new.len() as u64);
            assert_eq!(summary.packed_size, patch.len() as u64);
            assert_eq!(last, new.len() as u64);
            info(&mut &patch[..]).unwrap();
            assert!(try_apply(&patch, base).unwrap() == new);
            Some(patch)
        }
    }
}

/// The size of the patch, after a round trip.
fn diff(base: &[u8], new: &[u8]) -> usize {
    try_diff(base, new, Mode::Standard).unwrap().len()
}

/// A ZIP file as an office program writes it: text in XML, an image, and a font.
fn document(random: &mut Random) -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("[Content_Types].xml", random.text(1500)),
        ("word/document.xml", random.text(120_000)),
        ("word/styles.xml", random.text(30_000)),
        ("word/media/image1.jpeg", JPEG.to_vec()),
        ("word/media/image2.png", png(80, 60, 3000)),
        ("word/fonts/font1.odttf", random.bytes(20_000)),
    ]
}

fn zip_of(members: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let members: Vec<_> = members.iter().map(|(n, d)| (*n, &d[..])).collect();
    zip(&members)
}

fn insert(data: &[u8], at: usize, more: &[u8]) -> Vec<u8> {
    [&data[..at], more, &data[at..]].concat()
}

#[test]
fn small_and_unrelated_files() {
    let mut random = Random(10);
    let (text, noise) = (random.text(5000), random.bytes(5000));
    let files = [
        &b""[..],
        b"x",
        &text[..31],
        &text[..32],
        &text,
        &noise,
        JPEG,
    ];
    for base in files {
        for new in files {
            if base.is_empty() {
                assert!(try_diff(base, new, Mode::Standard).is_none());
                continue;
            }
            let size = diff(base, new);
            assert!(size <= new.len() + 400, "{}: {size}", new.len());
            if base == new {
                assert!(size <= 250, "{size}");
            }
        }
    }
}

#[test]
fn changes_at_every_place() {
    let mut random = Random(11);
    let base = random.bytes(300_000);
    for new in [
        base[..100_000].to_vec(),
        base[100_000..].to_vec(),
        insert(&base, 0, b"at the start"),
        insert(&base, 150_000, b"in the middle"),
        insert(&base, base.len(), b"at the end"),
        [&base[200_000..], &base[..200_000]].concat(),
        [&base[..], &base[..]].concat(),
    ] {
        let size = diff(&base, &new);
        assert!(size < 350, "{size}");
    }
}

#[test]
fn a_changed_sentence_in_a_document() {
    let mut members = document(&mut Random(12));
    let base = zip_of(&members);
    members[1].1 = insert(&members[1].1, 60_000, b"One more sentence. ");
    let new = zip_of(&members);
    let size = diff(&base, &new);
    assert!(size * 100 < new.len(), "{size} of {}", new.len());

    // The document is in an archive, with the same or another compression
    let outer = |inner: &[u8]| zip(&[("readme.txt", b"hello"), ("a.docx", inner)]);
    let size = diff(&outer(&base), &outer(&new));
    assert!(size * 50 < new.len(), "{size} of {}", new.len());
    let size = diff(&base, &outer(&new));
    assert!(size * 20 < new.len(), "{size} of {}", new.len());
    let size = diff(&outer(&base), &new);
    assert!(size * 20 < new.len(), "{size} of {}", new.len());
}

#[test]
fn every_format_comes_back() {
    let mut random = Random(13);
    let text = random.text(200_000);
    let changed = insert(&text, 100_000, b"something new");
    let photo = [&JPEG[..], b"trailer"].concat();
    let pairs = [
        (gzip(&text), gzip(&changed)),
        (
            pdf(&[zlib(&text), zlib(&text[..500])]),
            pdf(&[zlib(&changed), zlib(&text[..500])]),
        ),
        (png(300, 200, 8192), png(300, 210, 8192)),
        (JPEG.to_vec(), photo),
        (text.clone(), gzip(&text)),
        (gzip(&text), text.clone()),
        (gzip(&text), zip(&[("text", &changed)])),
    ];
    for (i, (old, new)) in pairs.iter().enumerate() {
        for mode in [Mode::Standard, Mode::Small] {
            let size = try_diff(old, new, mode).unwrap().len();
            assert!(size * 5 < new.len(), "{i}: {size} of {}", new.len());
        }
    }
}

/// The research prototype did not look at bytes that are stored without compression.
#[test]
fn stored_and_compressed_members_match() {
    let noise = Random(14).bytes(1 << 20);
    let image = png(200, 200, 4096);
    let stored = [&b"PK\x03\x04 stored: "[..], &noise, b" and ", &image].concat();
    let compressed = zip(&[("noise", &noise), ("image", &image)]);
    for (old, new) in [(&stored, &compressed), (&compressed, &stored)] {
        let size = diff(old, new);
        assert!(size * 100 < new.len(), "{size} of {}", new.len());
    }
}

#[test]
fn a_long_stream() {
    let mut random = Random(15);
    let mut lines = Vec::new();
    while lines.len() < 40 * MIB {
        lines.extend(format!("{} {}\n", random.below(1 << 30), lines.len()).bytes());
    }
    let old = gzip(&lines);
    let new = gzip(&insert(&lines, 20 * MIB, b"one new line\n"));
    assert!(new.len() > 12 * MIB);
    let patch = try_diff(&old, &new, Mode::Standard).unwrap();
    assert!(patch.len() * 100 < new.len(), "{}", patch.len());
    assert!(info(&mut &patch[..]).unwrap().groups >= 2);
}

/// The new file needs all parts of a stream over and over, and they do not fit in one
/// window. Reading the stream again every time would be too much work.
#[test]
fn a_patch_that_would_jump_too_much() {
    const SECTIONS: usize = 100;
    let mut random = Random(16);
    let sections = (0..SECTIONS).map(|_| random.bytes(8192).repeat(MIB / 8192));
    let content = sections.collect::<Vec<_>>().concat();
    let old = gzip(&content);
    let new = gzip(&[&content.repeat(4)[..], b"."].concat());
    let limit = limits::base_work(old.len() as u64);
    assert!((content.len()..4 * content.len()).contains(&(limit as usize)));
    assert!(diff(&old, &new) < new.len());
}

#[test]
fn too_much_content_is_no_patch() {
    let zeros = vec![0; 64 * MIB];
    let part = gzip(&zeros);
    let huge = part.repeat(limits::PATCH_CONTENT / zeros.len() + 1);
    let small = Random(17).text(1000);
    assert!(huge.len() < 4 * MIB);
    assert!(try_diff(&huge, &small, Mode::Standard).is_none());
    assert!(try_diff(&small, &huge, Mode::Standard).is_none());
    // A base file that would have to be copied too often
    let repeated = small.repeat(100);
    let result = try_diff(&small, &repeated, Mode::Standard);
    assert!(result.is_none_or(|patch| patch.len() < 2000));
}

fn two_versions() -> (Vec<u8>, Vec<u8>) {
    let mut members = document(&mut Random(18));
    let base = zip_of(&members);
    members[1].1 = insert(&members[1].1, 5000, b"changed");
    members[4].1 = png(80, 61, 3000);
    let archive = [("old.docx", base.clone()), ("new.docx", zip_of(&members))];
    (base, zip_of(&archive))
}

/// Writes a patch to the file named in the environment, for the next test.
#[test]
#[ignore = "runs in a process of its own"]
fn write_two_versions() {
    let (base, new) = two_versions();
    let patch = try_diff(&base, &new, Mode::Standard).unwrap();
    std::fs::write(std::env::var_os("AIRONE_PATCH").unwrap(), patch).unwrap();
}

#[test]
fn the_number_of_threads_does_not_matter() {
    let (base, new) = two_versions();
    let expected = try_diff(&base, &new, Mode::Standard).unwrap();
    for threads in ["1", "4"] {
        let name = format!("airone-{}-{threads}.air", std::process::id());
        let file = std::env::temp_dir().join(name);
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "write_two_versions", "--ignored"])
            .env("RAYON_NUM_THREADS", threads)
            .env("AIRONE_PATCH", &file)
            .status();
        assert!(status.unwrap().success());
        let patch = std::fs::read(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert!(patch == expected);
    }
}

#[test]
fn an_error_of_progress_ends_it() {
    let text = Random(19).text(100_000);
    let mut out = Vec::new();
    let stop = &mut |_| Err(std::io::Error::other("stop").into());
    let result = pack_patch(&text, &text[1..], &mut out, Mode::Standard, stop);
    assert!(result.is_err() && out.is_empty());
}
