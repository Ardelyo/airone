// The wasm core, as the page uses it, against files made by the Python AirOne.
// PYTHON names an interpreter that has AirOne and its core installed.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';

import '../app/engine.js';

const { AirOne } = globalThis;
const here = import.meta.dirname;
const python = process.env.PYTHON || 'python3';
const dir = mkdtempSync(join(tmpdir(), 'airone-web-'));
after(() => rmSync(dir, { recursive: true, force: true }));
execFileSync(python, ['-B', join(here, 'fixtures.py'), dir]);
const module = await WebAssembly.compile(readFileSync(join(here, '../dist/site/airone.wasm')));

const file = (name) => readFileSync(join(dir, name));
const sha = (data) => createHash('sha256').update(data).digest('hex');
const reader = (data) => ({ size: data.length, read: (at, length) => data.subarray(at, at + length) });

async function run(job, inputs, ...args) {
  const out = [];
  const core = await AirOne.create(module, inputs.map(reader), (chunk) => out.push(chunk));
  const result = AirOne[job](core, ...args);
  return { result, data: Buffer.concat(out), memory: core.memory?.buffer.byteLength };
}

async function opens(air, original, verified = true) {
  const { result, data } = await run('open', [file(air)]);
  assert.equal(result.ok, true, `${air}: ${JSON.stringify(result)}`);
  assert.equal(result.verified, verified);
  assert.equal(sha(data), sha(file(original)), air);
}

test('opens AIR2 files made by Python', () => opens('old.docx.air', 'old.docx'));

for (const codec of ['zstd', 'brotli', 'xz']) {
  test(`opens AIR1 files compressed with ${codec}`, () => opens(`air1-${codec}.air`, 'notes.txt'));
}

test('opens an AIR1 file without a fingerprint and says so', () => opens('air1-old.air', 'notes.txt', false));

test('opens streamed files', () => opens('stream.air', 'notes.txt'));

test('refuses an AIR1 file with a wrong fingerprint', async () => {
  const { result } = await run('open', [file('air1-wrong-hash.air')]);
  assert.equal(result.error, 'damaged');
});

test('names a strategy it cannot open', async () => {
  const { result } = await run('open', [file('air1-semantic.air')]);
  assert.deepEqual([result.error, result.strategy], ['unsupported', 'semantic_json']);
});

test('opens a patch only with the right older version', async () => {
  const older = file('old.docx');
  const missing = await run('open', [file('patch.air')]);
  assert.deepEqual([missing.result.error, missing.result.baseSize], ['needsBase', older.length]);
  const wrong = await run('open', [file('patch.air'), file('notes.txt')]);
  assert.equal(wrong.result.error, 'wrongBase');
  const right = await run('open', [file('patch.air'), older]);
  assert.equal(right.result.ok, true, JSON.stringify(right.result));
  assert.equal(sha(right.data), sha(file('new.docx')));
});

for (const name of ['photo.jpg', 'photo.docx']) {
  test(`opens ${name} as Python stored it`, () => opens(`${name}.air`, name));
}

for (const name of ['new.docx', 'notes.txt', 'random.bin', 'empty.txt', 'photo.jpg', 'progressive.jpg',
  'photo.docx']) {
  for (const small of [false, true]) {
    test(`Python opens what the browser makes from ${name}, small=${small}`, async () => {
      const packed = await run('pack', [file(name)], small);
      assert.equal(packed.result.ok, true, JSON.stringify(packed.result));
      pythonOpens(packed.data, name);
      if (name.startsWith('photo')) {
        assert.ok(packed.data.length < 0.95 * file(name).length, `${packed.data.length} bytes`);
      }
      const again = await run('open', [packed.data]);
      assert.equal(sha(again.data), sha(file(name)));
    });
  }
}

test('Python opens a patch made by the browser', async () => {
  const patch = await run('packPatch', [file('new.docx'), file('old.docx')]);
  assert.equal(patch.result.ok, true, JSON.stringify(patch.result));
  assert.ok(patch.data.length < file('new.docx').length / 4, `patch of ${patch.data.length} bytes`);
  pythonOpens(patch.data, 'new.docx', 'old.docx');
});

test('a small xz file cannot make the engine take much memory', async () => {
  const { result, data, memory } = await run('open', [file('air1-xz-bomb.air')]);
  assert.equal(result.error, 'damaged');
  assert.ok(data.length <= 100);
  assert.ok(memory < 200 << 20, `${memory >> 20} MiB`);
});

test('refuses a Brotli window that the Python reader refuses', async () => {
  const { result } = await run('open', [file('air1-brotli-window.air')]);
  assert.equal(result.error, 'damaged');
});

test('works when its memory is above 2 GiB', async () => {
  const out = [];
  const inputs = [reader(file('new.docx'))];
  const core = await AirOne.create(module, inputs, (chunk) => out.push(chunk));
  // Everything that the module reserves from now on lies above this
  core.memory.grow(33_000);
  const packed = AirOne.pack(core, false);
  assert.equal(packed.ok, true, JSON.stringify(packed));
  inputs[0] = reader(Buffer.concat(out.splice(0)));
  const opened = AirOne.open(core);
  assert.equal(opened.ok, true, JSON.stringify(opened));
  assert.equal(sha(Buffer.concat(out)), sha(file('new.docx')));
});

test('a file that cannot be read is not called damaged', async () => {
  for (const name of ['air1-zstd.air', 'air1-brotli.air', 'air1-xz.air', 'stream.air', 'old.docx.air']) {
    const good = file(name);
    // Gone from the start of the data, and gone near its end
    for (const readable of [600, good.length - 100]) {
      const failing = { size: good.length, read: (at, length) => {
        if (at + length > readable) throw new Error('gone');
        return good.subarray(at, at + length);
      } };
      const core = await AirOne.create(module, [failing], () => {});
      const result = AirOne.open(core);
      assert.equal(result.error, 'io', `${name} at ${readable}: ${JSON.stringify(result)}`);
    }
  }
});

for (const [older, newer] of [['flat-old.docx', 'flat-new.docx'], ['long-old.txt', 'long-new.txt']]) {
  test(`patch of ${newer}: opens in Python and fits in a browser`, async () => {
    const patch = await run('packPatch', [file(newer), file(older)]);
    assert.equal(patch.result.ok, true, JSON.stringify(patch.result));
    assert.ok(patch.memory < 500 << 20, `${patch.memory >> 20} MiB`);
    pythonOpens(patch.data, newer, older);
  });
}

function pythonOpens(air, original, base) {
  writeFileSync(join(dir, 'made.air'), air);
  const code = 'import sys\nfrom airone.api import AirOne\n'
    + 'AirOne().decompress_file(sys.argv[1], sys.argv[2], base=sys.argv[3] or None)';
  execFileSync(python, ['-B', '-c', code, join(dir, 'made.air'), join(dir, 'made.out'),
    base ? join(dir, base) : '']);
  assert.equal(sha(file('made.out')), sha(file(original)));
}

test('refuses damaged and cut off files without output', async () => {
  for (const name of ['old.docx.air', 'air1-zstd.air', 'air1-brotli.air', 'air1-xz.air', 'stream.air']) {
    const good = file(name);
    const flipped = Buffer.from(good);
    flipped[flipped.length - 40] ^= 0x10;
    for (const bad of [flipped, good.subarray(0, good.length - 7), good.subarray(0, 12)]) {
      const { result, data } = await run('open', [bad]);
      // Some bytes of xz carry nothing: then the result must still be the original
      if (result.ok) assert.equal(sha(data), sha(file(name === 'old.docx.air' ? 'old.docx' : 'notes.txt')), name);
      assert.ok(!result.ok || bad.length === good.length, `${name}, ${bad.length} bytes`);
    }
  }
});

test('says when a file is not from AirOne', async () => {
  const { result } = await run('open', [file('notes.txt')]);
  assert.equal(result.error, 'notAir');
});

test('a thousand damaged files never crash the engine or give a wrong result', async () => {
  const good = file('old.docx.air');
  let random = 1;
  const next = (n) => (random = (random * 48271) % 2147483647) % n;
  let crashes = 0;
  for (let i = 0; i < 1000; i += 1) {
    const bad = Buffer.from(good);
    for (let k = 0; k <= next(20); k += 1) bad[next(bad.length)] ^= 1 << next(8);
    try {
      const { result, data } = await run('open', [bad]);
      if (result.ok) assert.equal(sha(data), sha(file('old.docx')), `round ${i}`);
    } catch (error) {
      if (!(error instanceof WebAssembly.RuntimeError)) throw error;
      crashes += 1;
    }
  }
  assert.equal(crashes, 0);
});
