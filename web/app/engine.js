'use strict';
// Reads and writes AirOne files with the wasm core. No DOM and no network: the worker
// and the tests give it readers for the input files and a function for the output.
//
// A reader is {size, read(offset, length) -> Uint8Array}.

(function (root) {
  const MIB = 1 << 20;
  // What a browser tab can be asked to restore
  const MAX_OUTPUT = 4096 * MIB;
  const MAX_METADATA = 64 * MIB;
  const AIR1_HEADER = 512;
  const AIR1_CODECS = { traditional_zstd: 0, traditional_brotli: 1, traditional_lzma: 2 };
  // Older AIR1 files name their compressor only through their metadata
  const AIR1_OLD_KEYS = { kind: 'procedural_gradient', quality: 'traditional_brotli', preset: 'traditional_lzma' };

  const text = new TextDecoder();
  const fail = (error, extra) => ({ ok: false, error, ...extra });

  function kindOf(head) {
    const start = String.fromCharCode(...head.subarray(0, 10));
    if (start.startsWith('AIR2')) return 'air2';
    if (start.startsWith('AIR1')) return 'air1';
    if (start === 'AIRSTREAM1') return 'stream';
    return 'other';
  }

  async function create(module, files, write, progress) {
    let memory;
    const host = {
      host_read(file, ptr, len, at) {
        try {
          const part = files[file].read(at, len);
          // Addresses above 2 GiB arrive as negative numbers
          new Uint8Array(memory.buffer, ptr >>> 0, len >>> 0).set(part);
          return part.length;
        } catch {
          return -1;
        }
      },
      host_write(ptr, len) {
        try {
          // A copy: the memory of the module is reused and can move
          write(new Uint8Array(memory.buffer, ptr >>> 0, len >>> 0).slice());
          return 1;
        } catch {
          return 0;
        }
      },
      host_progress(done, total) {
        if (progress) progress(done, total);
      },
    };
    const { exports } = await WebAssembly.instantiate(module, { host });
    memory = exports.memory;

    function call(name, ...args) {
      exports[name](...args);
      const bytes = new Uint8Array(memory.buffer, exports.result_ptr() >>> 0, exports.result_len() >>> 0);
      return JSON.parse(text.decode(bytes.slice()));
    }

    return { files, call, memory };
  }

  // A JSON text of `length` bytes at `offset`, or null if it is not a JSON object
  function readJson(source, offset, length) {
    const bytes = source.read(offset, length);
    try {
      const value = JSON.parse(text.decode(bytes));
      return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
    } catch {
      return null;
    }
  }

  const isSize = (n) => Number.isSafeInteger(n) && n >= 0;

  function openAir1(core, source) {
    if (source.size < AIR1_HEADER) return fail('damaged');
    const head = source.read(0, AIR1_HEADER);
    const view = new DataView(head.buffer, head.byteOffset, head.byteLength);
    if (view.getUint16(4, true) !== 1) return fail('unsupported');
    const original = Number(view.getBigUint64(6, true));
    const packed = Number(view.getBigUint64(14, true));
    const metaLength = Number(view.getBigUint64(22, true));
    if (![original, packed, metaLength].every(isSize) || metaLength > MAX_METADATA
        || AIR1_HEADER + metaLength + packed > source.size) return fail('damaged');
    if (original > MAX_OUTPUT) return fail('tooLarge', { size: original });
    const meta = readJson(source, AIR1_HEADER, metaLength);
    if (!meta) return fail('damaged');

    let strategy = meta.strategy_name || meta.strategy;
    if (!strategy) {
      const key = Object.keys(AIR1_OLD_KEYS).find((k) => k in meta);
      strategy = key ? AIR1_OLD_KEYS[key] : 'traditional_zstd';
    }
    if (!Object.hasOwn(AIR1_CODECS, strategy)) return fail('unsupported', { strategy });

    const result = core.call('decode', AIR1_CODECS[strategy], AIR1_HEADER + metaLength, packed, original);
    if (!result.ok) return result;
    if (meta.sha256 === undefined) return { ...result, verified: false };
    return meta.sha256 === result.sha256 ? { ...result, verified: true } : fail('damaged');
  }

  function openStream(core, source) {
    if (source.size < 18) return fail('damaged');
    const head = source.read(10, 8);
    const length = Number(new DataView(head.buffer, head.byteOffset, 8).getBigUint64(0));
    if (!isSize(length) || length > MAX_METADATA || 18 + length > source.size) return fail('damaged');
    const manifest = readJson(source, 18, length);
    if (!manifest || !Array.isArray(manifest.windows)
        || !isSize(manifest.total_original_size)) return fail('damaged');
    const total = manifest.total_original_size;
    if (total > MAX_OUTPUT) return fail('tooLarge', { size: total });
    if (manifest.windows.length !== manifest.window_count) return fail('damaged');

    const data = 18 + length;
    let position = 0;
    let written = 0;
    for (const w of manifest.windows) {
      if (!w || w.stream_offset !== position || !isSize(w.compressed_size) || w.compressed_size < 1
          || !isSize(w.original_size) || w.original_size > total - written
          || data + position + w.compressed_size > source.size) return fail('damaged');
      const result = core.call('decode', 0, data + position, w.compressed_size, w.original_size);
      if (!result.ok) return result;
      if (result.sha256 !== w.checksum) return fail('damaged');
      position += w.compressed_size;
      written += w.original_size;
    }
    return written === total ? { ok: true, size: total, verified: true } : fail('damaged');
  }

  // Restores core.files[0]. core.files[1], if there, is the older version of a patch.
  function open(core) {
    try {
      return openFile(core);
    } catch (error) {
      if (error instanceof WebAssembly.RuntimeError) throw error;
      return fail('io');
    }
  }

  function openFile(core) {
    const [source, base] = core.files;
    const kind = kindOf(source.read(0, Math.min(10, source.size)));
    if (kind === 'air1') return openAir1(core, source);
    if (kind === 'stream') return openStream(core, source);
    if (kind !== 'air2') return fail('notAir');
    const result = core.call('unpack', base ? base.size : -1, MAX_OUTPUT);
    return result.ok ? { ...result, verified: true } : result;
  }

  const pack = (core, small) => core.call('pack', core.files[0].size, small ? 1 : 0);

  // core.files[0] is the new version, core.files[1] the older one
  // Changes are always written in standard mode: small mode makes them about a tenth
  // smaller, but takes twice the memory and many times as long
  const packPatch = (core) => core.call('pack_patch', core.files[1].size, core.files[0].size);

  root.AirOne = { create, kindOf, open, pack, packPatch, MAX_OUTPUT };
})(globalThis);
