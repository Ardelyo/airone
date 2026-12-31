'use strict';
// One job per worker: the page ends it afterwards, which gives back all its memory.

const PART = 16 << 20;

self.onmessage = async ({ data: { module, job, file, base, small } }) => {
  // The output is collected in Blobs, which the browser may keep outside of memory
  const parts = [];
  let chunks = [];
  let waiting = 0;
  const flush = () => {
    parts.push(new Blob(chunks));
    chunks = [];
    waiting = 0;
  };
  const write = (chunk) => {
    chunks.push(chunk);
    waiting += chunk.length;
    if (waiting >= PART) flush();
  };

  let shown = 0;
  const progress = (done, total) => {
    const now = Date.now();
    if (now - shown > 100) {
      shown = now;
      self.postMessage({ type: 'progress', done, total });
    }
  };

  const reader = new FileReaderSync();
  const source = (blob) => ({
    size: blob.size,
    read: (at, length) => new Uint8Array(reader.readAsArrayBuffer(blob.slice(at, at + length))),
  });

  let result;
  try {
    const files = base ? [source(file), source(base)] : [source(file)];
    const core = await AirOne.create(module, files, write, progress);
    if (job === 'pack') result = AirOne.pack(core, small);
    else if (job === 'patch') result = AirOne.packPatch(core);
    else result = AirOne.open(core);
  } catch (error) {
    // A panic or an allocation that failed stops the module
    result = { ok: false, error: 'crash', message: String(error) };
  }
  let blob = null;
  if (result.ok) {
    flush();
    blob = new Blob(parts, { type: 'application/octet-stream' });
  }
  self.postMessage({ type: 'done', result, blob });
};
