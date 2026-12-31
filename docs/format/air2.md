# AIR2 file format, version 1

An AIR2 file stores one original file in a smaller form and restores it bit for
bit. It takes DEFLATE and JPEG data inside the original apart, stores the
content with a stronger codec, and keeps a recipe for rebuilding the original
bytes. A [patch](#patches) only stores what an older version of the file, the base
file, does not have.

All integers are little-endian. `varint` is unsigned LEB128, at most 10 bytes,
in its shortest form. A reader rejects the file whenever a rule here is broken.

## Layout

```
Header        32 bytes
              blocks of kind 128 to 255, which may be skipped
Base          one block, only in patches
Group 0..n    lane blocks, then one recipe block that closes the group;
              in patches one block
Footer        one block
Trailer       16 bytes; nothing follows it
```

### Header

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 4 bytes | `AIR2` |
| 4 | u8 | Format version, 1 |
| 5 | u8 | Kind: 0 = file, 1 = patch |
| 6 | u16 | Required features, 0. A reader rejects any bit it does not know |
| 8 | u64 | Size of the original file |
| 16 | u32 | Largest content size of any group (an upper bound), at most 32 MiB |
| 20 | u8 | DEFLATE recipe version, 1 |
| 21 | u8 | JPEG recipe version, 1 |
| 22 | u16 | 0 |
| 24 | u64 | XXH64 (seed 0) of bytes 0–23 |

### Block

| Offset | Type | Meaning |
|---:|---|---|
| 0 | u8 | Kind: 1 = lane, 2 = recipe, 3 = footer, 4 = base, 5 = patch group, 128–255 = may be skipped |
| 1 | u8 | Lane number; 0 for all other kinds |
| 2 | u8 | Codec: 0 = stored, 1 = zstd. 2 is reserved for xz |
| 3 | u8 | 0 |
| 4 | u32 | Original length, 1 byte to 4 MiB; for kind 5 see [Patch group](#patch-group) |
| 8 | u32 | Stored length: equal to the original length for codec 0, smaller for codec 1; for kind 5 see [Patch group](#patch-group) |
| 12 | u32 | 0 |
| 16 | u64 | XXH64 (seed 0) of bytes 0–15 followed by the stored bytes |
| 24 | | Stored bytes |

The hash is checked before the block is decompressed. A zstd block is
exactly one frame with a window of at most 4 MiB, and nothing after it. The footer always uses codec 0.

Blocks of kind 128 to 255 are only allowed directly after the header. None are defined
yet. A reader checks their hash and that bytes 3 and 12–15 are 0, ignores bytes 1, 2
and 4–7, and goes on. All of them together have at most 64 KiB, including the 24 bytes
before their data.

### Lanes

| Lane | Content |
|---:|---|
| 0 | Bytes copied from the original |
| 1 | Text and PDF page content |
| 2 | XML |
| 3 | Fonts |
| 4 | Pixels |
| 5 | Other binary data |
| 6 | JPEG images in Lepton form |
| 7 | DEFLATE corrections |

A lane is the concatenation of its blocks in the group. All of them except the last
have the full length of 4 MiB. Within a group, lane numbers never decrease. The choice between lanes 0–5 only affects size.

### Footer and trailer

The footer block contains:

- varint: number of groups
- per group, four varints: position of its first block in the AIR2 file, position
  of its output in the original, length of its output, and the number (from 0) of the
  group where reading can start (its own number, or the first group of the long
  stream it continues)
- 32 bytes: SHA-256 of the original file

The trailer is the position of the footer block as u64, then `AIR2END\0`.

A reader that goes from front to back needs no index. It compares the footer
with what it has read.

## Recipe

A recipe is a list of operations until the end of the block. Each one produces
the next bytes of the original, and takes its input from the front of the unused
part of a lane. After the last operation every lane of the group is used up.

**1: RAW.** `u8 lane` (0–5), `varint length` (at least 1). Copies the bytes.

**2: DEFLATE.** Rebuilds a DEFLATE stream.

| Field | Meaning |
|---|---|
| u8 flags | bit 0: an Adler-32 of the content follows the stream. bit 1: nested. bits 2–3: part. Other bits 0 |
| varint | content length |
| varint | corrections length, taken from lane 7 |
| varint | length of the rebuilt stream without Adler-32, at least 1 |
| not nested: u8 | lane of the content (0–5) |
| nested: varint | number of operations that produce the content, at least 1. They follow directly |

Part: 0 = whole stream, 1 = first, 2 = middle, 3 = last part of a long stream.

**3: PNG.** Rebuilds consecutive `IDAT` chunks, including lengths and CRCs.

| Field | Meaning |
|---|---|
| 2 bytes | zlib header |
| varint | number of chunks, at least 1 |
| varint per chunk | data length |
| | the fields of DEFLATE, with bit 0 set, bit 1 clear and part 0 |

The chunk lengths add up to 2 + stream length + 4.

**4: JPEG.** `varint` Lepton length (taken from lane 6), `varint` JPEG length (at
least 1), `varint` coefficient memory in units of 64 KiB, at least 1.

**5: COPY.** Only in patches, and never nested. zigzag varint: distance from the end
of the previous COPY in this group (at first from 0) to the first byte in the base file.
varint: length, at least 1. Copies these bytes of the base file. They may be as many as
the base file has; they do not count as built bytes.

**6: ADD.** Only in patches. `u8 lane` (0–5), zigzag varint: distance from the end of the
previous ADD in this group (at first from 0) to the first byte in the window of the
group. varint: length, at least 1. Every byte is the sum, modulo 256, of the next byte of
the lane and the next byte of the window. All of them must be inside the window.

A zigzag varint holds a number that may be negative: *n* ≥ 0 is stored as 2*n*, and
*n* < 0 as −2*n* − 1.

### Long streams

A stream whose content does not fit in one group is split at DEFLATE block
boundaries. Each part is the only operation of its group. Parts 2 and 3 continue
the stream of the group directly before them and use its state: the last 32 KiB of
content, the match-finder state, and pending bits. Part 1 and 2 never carry an
Adler-32; in part 3 it covers the whole content. The content of a part is only nested in
patches, and then all its operations are RAW or ADD. A stream may end after part 1
or 2; the rest of the original then follows in other groups.

## Patches

A patch has kind 1 in its header. Its first block after those that may be skipped is the
base block, and every group is one patch group block. Positions in the base file refer to
the file as it is, so a patch can be used by any program, however it takes files apart.

A reader compares size and SHA-256 of the base file with the base block before it writes
anything.

### Base block

Kind 4, codec 0 or 1. It lists parts of the base file, the segments. They are numbered
from 0, in the order of the list. Each has at most 64 MiB, whether a group uses it or not.

| Type | Meaning |
|---|---|
| u64 | size of the base file, at least 1 |
| 32 bytes | SHA-256 of the base file |
| varint | number of segments |
| per segment | varint depth, 0 to 4 |
| | per level of depth: zigzag varint position of a DEFLATE stream, varint 2 × length, plus 1 for a PNG stream |
| | position and length (at least 1) of the segment in the content of the innermost stream; without depth, in the base file |

- The first level is a stream in the base file, the second a stream in the content of the
  first, and so on.
- The position of a stream is stored as the distance from the end of the previous stream
  *on the same level in the whole list*, at first from 0. It does not start again when the
  stream around it changes.
- The position of a segment is a plain varint. Only without depth it is a zigzag varint:
  the distance from the end of the previous segment without depth, at first from 0.
- A stream does not include a zlib header or an Adler-32.
- A PNG stream is a row of whole `IDAT` chunks, from the length field of the first to the
  CRC of the last. Their data joined is a zlib header of 2 bytes, the DEFLATE stream, and
  an Adler-32. Nobody checks CRC and Adler-32.

A writer only names streams that zlib's `inflate` accepts from beginning to end: complete
Huffman codes (except for a single code of one bit, or no distance codes at all), at most
286 and 30 symbols, no distance to before the start, and an end exactly at the length in
the list. A reader rejects a patch if a
stream ends before a segment does. It may be more tolerant otherwise, because the SHA-256
in the footer protects the result.

Four segments: 50 bytes from a PNG stream at 40; 30 bytes from a stream inside another
one at 200; 9 bytes from a stream inside another one at 300; and 5 bytes of the file.

```
04                      4 segments
01  50 C9 01  03 32     PNG stream at 0 + 40, 100 bytes; from 3, 50 bytes
02  78 78     14 28     stream at 140 + 60, 60 bytes; in it one at 0 + 10, 20 bytes;
              00 1E     from 0, 30 bytes
02  50 64     31 10     stream at 260 + 40, 50 bytes; in it one at 30 - 25, 8 bytes;
              00 09     from 0, 9 bytes
00  14 05               the file from 0 + 10, 5 bytes
```

### Patch group

Kind 5, codec 0 or 1.

| Type | Meaning |
|---|---|
| varint | first segment |
| varint | number of segments, 0 for none |
| 8 varints | lengths of lanes 0 to 7 |
| varint | length of the recipe, 1 byte to 4 MiB |
| | lanes 0 to 7 and the recipe, joined; for codec 1 as one zstd frame |

The numbers are not compressed. The original length in the block header is the length of
the lanes and the recipe together, at most 36 MiB. The stored length includes the numbers
and is at most 128 more than the original length.

The *window* of a group is the content of its segments, joined. ADD operations refer to
it, and the zstd frame uses it as a raw prefix: matches may refer to it as if it came directly before the group. The frame
names no dictionary. Its own window has at least the original length and at most 128 MiB:
decoders differ in whether a frame can refer to the prefix from behind its own window.

Neither the first segment nor the end (first segment plus number) ever moves back from one
group to the next, and the end is at most the number of segments. That also holds for
groups that use none.

### Limits of a patch

The limits below also hold for the groups of a patch. These come on top. *Base* is the
size of the base file.

| | Limit |
|---|---:|
| Window of a group | 64 MiB |
| Segments | 65,536 |
| Content of all streams around one segment | 64 MiB |
| Work for reading the base file | 64 × base + 256 MiB |
| Bytes of all COPY operations together | 16 × base |
| Number of COPY operations | base ÷ 16 + 262,144 |

*Work* is counted for the segments that some window uses, in the order of the list:

- 1 for every byte of a segment without depth.
- 1 for every byte of content that is read from a stream, up to the end of the segment.
  This includes the bytes before the segment.
- 1,024 for every DEFLATE block that is started. The next block is only started when more
  bytes are needed.
- 1,024 for every `IDAT` chunk of a PNG stream when the stream is opened.

A stream stays open until a segment is in another stream or starts before the end of the
previous segment in it; then it is read again from its beginning. Segments without depth
do not close it.

The streams around it are read to their end. For the next segment with depth they are read
again only from the first level on which the streams *around* the two segments differ, or
on which only one of them has a stream around it. The stream that a segment is in counts
separately from the streams around segments: reading the one never saves reading the
other. A reader may do less, but it counts like this.

An example without the cost of blocks: stream A has 1,000 bytes of content, and stream C
in it 10. Segments with the first 10 bytes of A, C, C, A, C cost 10 + (1,000 + 10) + 10 +
10 + (1,000 + 10). The third starts before the end of the second, so C is read again, but A
is kept. The fourth has no stream around it, so for the fifth A is read in full again.

## Limits

These limits are part of the format. Writers stay within them and readers enforce
them before rebuilding anything.

| Per group | Limit |
|---|---:|
| Content: all lanes together | 32 MiB, and the value in the header |
| Built bytes: output, plus the content of every nested stream | 64 MiB |
| Recipe | 4 MiB |
| Operations of any kind | 262,144 |
| DEFLATE, PNG and JPEG operations | 65,536 |
| Nesting depth of operations | 4 |
| Coefficient memory of one JPEG | 192 MiB |
| Coefficient memory of all JPEG operations together | 512 MiB |

A DEFLATE recipe can also ask for a lot of work, because the match finder follows
chains of earlier positions with the same hash. Every position that it visits is one
step. These limits hold for every whole stream and for every part of a long one:

| Per search or stream | Limit |
|---|---:|
| One search | 4,096 steps |
| Whole stream or part | 4,096 steps, plus 64 per byte of its content |
| Whole stream or part | 64 blocks, plus 1 per 8 bytes of its content |

The last limit is there because empty blocks take time without taking steps.

An operation that is not inside another one has depth 1. All kinds count, also RAW and ADD:
in four DEFLATE operations inside each other, the innermost takes its content from a lane.

A JPEG operation is limited by the length of its JPEG, because a Lepton file of a few
hundred bytes can describe a huge empty image:

| Per byte of the JPEG | Limit |
|---|---:|
| Pixels (width times height) | 512 |
| Blocks times scans, for a progressive image | 96 |

Blocks times scans of a progressive image are also limited to 8,192 per unit of the
coefficient memory in its recipe.

The JPEG header and the data after the image may each be as long as the JPEG. The
limits of the `lepton_jpeg` library still hold: 16,386 × 16,386 pixels, 4,096 scans, and
2^26 blocks times scans.

A writer that would exceed any of these stores the stream or image as it is.

The output of all groups adds up to the original size in the header.

There is no limit on the original size. A program that opens files from strangers
should set one, because a small file can describe a very large original. It should
also set a time limit: the limits above bound the memory and the work per group, but a
file made for that purpose can still need about ten seconds of processor time for each
group. For patches, reading the base file comes on top: up to about 10 nanoseconds per
unit of work. That is a minute for a base file of 100 MB, and one group can use all of it.
The hashes detect damage; they do not prove who made the file.

## DEFLATE recipe, version 1

Version 1 is the behaviour of `core/vendor/preflate-rs`, a modified copy of
preflate-rs 0.7.6. The corrections of a whole stream or part 1 begin with the
parameters of the match finder, in the byte layout described in
`core/vendor/preflate-rs/src/params_codec.rs`. The corrections themselves follow,
coded with the adaptive binary coder in `src/bool_coder.rs`. Parts 2 and 3 have
corrections only.

Any change in that code which alters how existing recipes are read needs a new
version number, and the old code stays available to read version 1.

## JPEG recipe, version 1

A Lepton file as written by `core/vendor/lepton_jpeg`, a copy of lepton_jpeg 0.5.9,
with the 16-bit DC estimate and 16-bit prediction switched on.
