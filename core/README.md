# airone-core

Writes and reads [AIR2 files](../docs/format/air2.md): PDF, ZIP, Office, GZIP and JPEG
files in a smaller form that is restored bit for bit. AirOne uses it from Python.

```bash
pip install maturin
maturin build --release        # writes a wheel to target/wheels/
```

```python
import airone_core

with open("a.pdf", "rb") as src, open("a.pdf.air", "wb") as out:
    airone_core.pack(src, size, out, mode="standard")   # or "small"
with open("a.pdf.air", "rb") as src, open("copy.pdf", "wb") as out:
    airone_core.unpack(src, out, max_output=10**9)
```

`unpack` writes to `out` before the last check, so throw the output away when it
raises an error. `airone/core/atomic.py` does that for AirOne.

## Tests

```bash
cargo test --release
cargo run --release --example measure -- FILE...
```

`vendor/` holds modified copies of two libraries, see [THIRD_PARTY.md](THIRD_PARTY.md).
