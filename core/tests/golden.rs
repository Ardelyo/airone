//! Files written by the first release have to stay readable forever. If one of these
//! tests fails, the change needs a new version number in the format.

mod common;

use std::{fs, path::PathBuf};

use airone_core::Mode;
use common::*;

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name)
}

#[test]
fn old_files_can_still_be_read() {
    for name in ["mixed.zip", "document.pdf", "long.gz"] {
        let packed = fs::read(path(&format!("{name}.air"))).unwrap();
        let original = fs::read(path(name)).unwrap();
        assert!(try_unpack(&packed).unwrap() == original, "{name}");
    }
}

#[test]
fn old_patches_can_still_be_read() {
    let read = |name| fs::read(path(name)).unwrap();
    let patch = read("new.zip.air");
    assert!(try_apply(&patch, &read("base.zip")).unwrap() == read("new.zip"));
}

/// Only for a new version of the format:
/// `cargo test --test golden write_golden_files -- --ignored`
#[test]
#[ignore]
fn write_golden_files() {
    let mut random = Random(77);
    let png = png(120, 90, 500);
    let inner = zip(&[("d.png", &png), ("e.xml", &random.text(5000))]);
    let noise = random.bytes(3000);
    let mixed = zip(&[
        ("a.xml", &random.text(20_000)),
        ("b.zip", &inner),
        ("c.jpg", JPEG),
        ("f.jpg", PROGRESSIVE_JPEG),
        ("g.bin", &noise),
    ]);
    let pages = [zlib(&random.text(9000)), JPEG.to_vec(), zlib(&noise)];
    let long = gzip(&random.text(1 << 14).repeat(2800));
    for (name, original) in [
        ("mixed.zip", mixed),
        ("document.pdf", pdf(&pages)),
        ("long.gz", long),
    ] {
        fs::write(path(name), &original).unwrap();
        let packed = try_pack(&original, Mode::Small).unwrap();
        fs::write(path(&format!("{name}.air")), packed).unwrap();
    }
}

/// Only for a new version of the format:
/// `cargo test --test golden write_golden_patch -- --ignored`
#[test]
#[ignore]
fn write_golden_patch() {
    let (base, new) = all_kinds();
    let patch = try_diff(&base, &new, Mode::Small).unwrap();
    for (name, data) in [("base.zip", base), ("new.zip", new), ("new.zip.air", patch)] {
        fs::write(path(name), data).unwrap();
    }
}
