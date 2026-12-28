# One-off measurements (28 Dec 2026, 4 cores, Linux x86-64)

## pyonly.py: DEFLATE streams reproduced by guessing zlib parameters (max 40 streams per file)
arxiv_versions streams 360 exact 77% bytes exact 60%
nap_docx streams 563 exact 0% bytes exact 0%
nap_pptx streams 1000 exact 0% bytes exact 0%
nap_xlsx streams 388 exact 0% bytes exact 0%
pdf_web streams 1192 exact 46% bytes exact 32%
zip_wheels streams 320 exact 100% bytes exact 100%

## frame.py: size cost of independent frames, zstd-12, 36 files > 1 MB
128K +9.9%  512K +5.9%  1M +3.9%  4M +1.6%
auditor re-run, zstd-19 per lane, 186 files, 1M: 61.2% -> 64.0% of original (+4.6%)

## dictx.py: 1 MB shared dictionary, 5-fold, XML part of Office files under 100 KB of XML
docx all xml: deflate 1145185 solid zstd19 608327 +1MB dict 474484 | small docs n= 22 [713591, 367974, 255448] 51.6% -> 35.8%
xlsx all xml: deflate 9001321 solid zstd19 4392990 +1MB dict 4257302 | small docs n= 16 [485504, 294938, 218546] 60.7% -> 45.0%
pptx all xml: deflate 4062174 solid zstd19 819806 +1MB dict 713982 | small docs n= 14 [902976, 222901, 162901] 24.7% -> 18.0%

## bitflip.py
b'AIRX' silent wrong outputs: 0 / 200
b'AIR0' silent wrong outputs: 200 / 200

## no-verify-experiment.patch, 25 large files, level 3
verify on: pack 8.0 MB/s, off: pack 10.4 MB/s, exact 28-29 MB/s

## One long DEFLATE stream (gzip -6, 115.7 MB plaintext)
original 29,233,670 -> 25,941,658 bytes; pack 12.38 s; exact 4.57 s; gzip -dc 0.69 s; peak RAM ~520 MB; byte-identical

## Design follow-up: zstd level sweep, every other file of the 179-file set (90 files, 82 MB), whole streams
level 3: 77.5% pack 6.2 MB/s | 9: 72.0% 6.1 | 12: 71.4% 4.8 | 15: 70.6% 2.3 | 19: 66.6% 0.7 (exact restore 22-24 MB/s, all identical)
level >= 9 also enables a 128 MB window and long-distance matching; level 3 does not

## Design follow-up: chunked preflate on the same long GZIP stream, zstd-3
8 MB chunks: 26,085,096 bytes, peak RSS 151 MB, restore 3.3 s | 32 MB chunks: 25,960,238 bytes, 337 MB, 3.4 s; both byte-identical

## Design follow-up: AirOne v1 on results/corpus
gradient_4096.png -> 687 bytes (procedural_gradient), decompress_file raises ZstdError; decoded with the right strategy it differs by 1 level in red

## Design follow-up: findings from the format review, re-run
one random bit flipped in AIR1 files, 60 times each: original.png 60 silently wrong; text_medium.txt 34 silently wrong, 22 rejected
preflate-rs 0.7.6, 3,000,000 empty static-Huffman blocks: 17,753 bytes of corrections, 0 bytes of plaintext -> 3,750,000 bytes, 315 MB peak RSS, 5.4 s
