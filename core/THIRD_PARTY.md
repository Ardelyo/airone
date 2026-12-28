# Third-party code

`vendor/` holds two libraries whose behaviour is part of the AIR2 format. They are
copies instead of dependencies because a newer release could stop reading existing
files: preflate-rs 0.8 rejects data written by 0.7.

| Folder | Source | SHA-256 of the package | Licence |
|---|---|---|---|
| `vendor/preflate-rs` | crates.io, preflate-rs 0.7.6 | `1a2e9d0ac8c6cd9bb134681e11b5a32c7c56b89c5958cf785775080def38537c` | Apache-2.0, Microsoft Corporation |
| `vendor/lepton_jpeg` | crates.io, lepton_jpeg 0.5.9 | `69003b209d96151ec62e8d819623682d6eea5317aac38829356799a504d33caa` | Apache-2.0, Microsoft Corporation |

The packages contain neither the licence text nor the `NOTICE.txt` that their source
headers mention. `LICENSE` is the Apache-2.0 text from the preflate-rs repository.
That repository has no notice file. The lepton_jpeg repository was not checked.

The first commit that added `vendor/` contains the packages unmodified.

## Changes to preflate-rs

- `cabac` (LGPL-3.0) is replaced by `src/bool_coder.rs`, written for AirOne.
- `bitcode`, whose format may change, is replaced by the fixed layout in
  `src/params_codec.rs`. It rejects parameters outside the allowed range.
- `RecreateStreamProcessor::recompress_limited` limits the output and keeps no blocks.
- The plain text limit also counts stored blocks.
- Sizes of Huffman tables and token lists read from corrections are checked before
  memory is reserved.

Its own tests need the sample files of the preflate-rs repository at
`vendor/samples`. Only `bool_coder`, `params_codec` and the output limit tests run
without them.

## Changes to lepton_jpeg

- The Git revision stored in the output is fixed to 0, and `git-version` is removed.

## Other dependencies

All other libraries come from crates.io and are listed in `Cargo.lock`.
