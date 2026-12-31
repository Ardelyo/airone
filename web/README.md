# AirOne in the browser

One page that shrinks files and opens `.air` files. It runs the same Rust core as the
app, compiled to WebAssembly. Nothing is uploaded.

## Build and test

```bash
rustup target add wasm32-unknown-unknown
python web/build.py          # needs clang, because zstd is written in C
```

- `web/dist/airone.html` is the whole app in one file. Open it from disk, or send it to
  someone.
- `web/dist/site/` is the same app for a web server. Any static host works; it has to be
  served over `http` or `https`.

The tests need AirOne with its core installed in the interpreter named by `PYTHON`, and
for the browser tests Playwright with Chromium:

```bash
PYTHON=python node --test web/test/engine.test.mjs
PYTHON=python node --test web/test/browser.test.mjs
```

## What it does

- Makes any file a `.air` file (AIR2). The app opens these when the Rust core is installed.
- Opens AIR2 files and patches, and AIR1 and streamed files that were compressed with
  zstd, Brotli or xz.
- Sends only the changes to an older version, if that is at least 20% smaller than the
  whole file. Both files have to be under 512 MB. Changes are written in standard mode,
  also when "smaller" is ticked: small mode took many times as long for about a tenth.

## Limits

- **Speed.** The browser uses one thread. On 190 public files it made `.air` files at
  about 1.2 MB/s and opened them at about 5 MB/s (Node, 4-core server; the app does
  about 5 and 20). A 142 MB ZIP of photos took two minutes to make in Chromium.
- **Memory.** A 600 MB file worked in desktop Chromium and took about 1.9 GB of memory.
  Phones have not been tested, and will give up earlier. Like the app, it refuses an
  xz stream that would need more than 128 MiB to decode.
- Only tested in Chromium on Linux. Firefox, Safari and real phones are untested.
- Older AIR1 files made with the JSON, PDF or image strategies are not supported; the
  page says so and points to the app.
- One file at a time goes into a `.air` file; folders are not supported.

## Layout

| Path | Content |
|---|---|
| `core/` | WebAssembly wrapper around `airone-core` |
| `app/engine.js` | reads the containers and calls the module; no DOM |
| `app/worker.js` | runs one job, then is ended |
| `app/app.js`, `index.html`, `app.css` | the page, in Indonesian and English |
| `build.py` | puts it together |
| `font/` | Bricolage Grotesque, SIL Open Font License |
