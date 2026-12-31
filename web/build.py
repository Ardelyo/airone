#!/usr/bin/env python3
"""Builds the web app: dist/site/ to put on a web server, and dist/airone.html, one
file that works when it is opened from disk.

Needs the Rust target wasm32-unknown-unknown and clang (zstd is written in C).
"""

import base64
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

WEB = Path(__file__).resolve().parent
APP = WEB / "app"
DIST = WEB / "dist"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", WEB / "core" / "target"))

# The limit of wasm32, so that large files fit where the browser allows it
RUSTFLAGS = (
    "-C target-feature=+simd128 "
    "-C link-arg=-zstack-size=8388608 "
    "-C link-arg=--max-memory=4294967296"
)


# default-src does not cover these: a form could send a file to another server
NEVER = "form-action 'none'; base-uri 'none'"


def find_llvm_ar() -> str:
    """Some systems only install llvm-ar with its version in the name."""
    names = ["llvm-ar"] + [f"llvm-ar-{v}" for v in range(21, 13, -1)]
    return next((name for name in names if shutil.which(name)), "llvm-ar")


def build_wasm() -> bytes:
    env = dict(os.environ, RUSTFLAGS=RUSTFLAGS)
    env.setdefault("CC_wasm32_unknown_unknown", "clang")
    env.setdefault("AR_wasm32_unknown_unknown", find_llvm_ar())
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target", "wasm32-unknown-unknown"],
        cwd=WEB / "core",
        env=env,
        check=True,
    )
    return (TARGET / "wasm32-unknown-unknown" / "release" / "airone_web.wasm").read_bytes()


def source(name: str) -> str:
    return (APP / name).read_text(encoding="utf-8")


def csp_hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def page(style: str, scripts: str, policy: str) -> str:
    return (
        source("index.html")
        .replace("{{policy}}", policy)
        .replace("{{style}}", style)
        .replace("{{scripts}}", scripts)
    )


def build_site(wasm: bytes, font: bytes) -> None:
    site = DIST / "site"
    site.mkdir(parents=True)
    policy = (
        "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src blob:; "
        "style-src 'self'; font-src 'self'; connect-src 'self'; " + NEVER
    )
    (site / "index.html").write_text(
        page(
            '<link rel="stylesheet" href="app.css">',
            '<script src="engine.js"></script><script src="app.js"></script>',
            policy,
        ),
        encoding="utf-8",
    )
    style = source("app.css").replace("{{font}}", "font.woff2")
    (site / "app.css").write_text(style, encoding="utf-8")
    for name in ("engine.js", "app.js", "worker.js"):
        shutil.copy(APP / name, site / name)
    (site / "airone.wasm").write_bytes(wasm)
    (site / "font.woff2").write_bytes(font)
    shutil.copy(WEB / "font" / "OFL.txt", site / "font-license.txt")


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def inline(script: str) -> str:
    """Nothing in a script may end its element."""
    return script.replace("</", "<\\/")


def build_single(wasm: bytes, font: bytes) -> None:
    style = source("app.css").replace("{{font}}", "data:font/woff2;base64," + b64(font))
    # The worker gets its code as a string, from which the page makes a Blob
    worker = source("engine.js") + source("worker.js")
    embedded = (
        f"globalThis.AIRONE_EMBED = {{ wasm: '{b64(wasm)}', "
        f"worker: {inline(json.dumps(worker))} }};"
    )
    scripts = [embedded, inline(source("engine.js")), inline(source("app.js"))]
    allowed = " ".join(csp_hash(s) for s in scripts)
    policy = (
        f"default-src 'none'; script-src {allowed} 'wasm-unsafe-eval' blob:; "
        f"worker-src blob:; style-src {csp_hash(style)}; font-src data:; connect-src 'none'; "
        + NEVER
    )
    (DIST / "airone.html").write_text(
        page(
            f"<style>{style}</style>",
            "".join(f"<script>{s}</script>" for s in scripts),
            policy,
        ),
        encoding="utf-8",
    )


def main() -> None:
    wasm = build_wasm()
    font = (WEB / "font" / "bricolage-grotesque.woff2").read_bytes()
    shutil.rmtree(DIST, ignore_errors=True)
    build_site(wasm, font)
    build_single(wasm, font)
    for path in (DIST / "airone.html", DIST / "site" / "airone.wasm"):
        print(f"{path.relative_to(WEB)}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
