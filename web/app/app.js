'use strict';
// The page. Every job runs in a worker of its own, one at a time.

(function () {
  const TEXT = {
    id: {
      title: 'AirOne: kecilkan file, buka lagi sama persis',
      headline: 'Kecilkan file. Buka lagi, sama persis.',
      lead: 'Semuanya diproses di perangkatmu. Tidak ada file yang diunggah.',
      dropTitle: 'Taruh file di sini',
      dropHint: 'File .air akan dibuka. File lain akan dikecilkan.',
      choose: 'Pilih file',
      small: 'Lebih kecil lagi (lebih lama)',
      typicalTitle: 'Biasanya jadi sekecil apa',
      typicalNote: 'Ukuran hasil dibanding aslinya, diukur pada 190 file publik. File kamu bisa berbeda. Video dan file terenkripsi hampir tidak mengecil.',
      howTitle: 'Kenapa bisa mengecil lagi',
      how: 'Di dalam PDF, Word, dan ZIP, isinya sudah dimampatkan dengan cara lama. AirOne membongkarnya, mengemas ulang lebih rapat, lalu saat dibuka menyusunnya kembali byte demi byte.',
      private: 'Halaman ini dilarang oleh pengaturan keamanannya sendiri untuk mengirim file ke server lain.',
      waiting: 'Menunggu giliran',
      working: 'Sedang diproses',
      cancel: 'Batalkan',
      cancelled: 'Dibatalkan.',
      download: 'Unduh',
      downloadChanges: 'Unduh perubahan saja ({size})',
      downloadWhole: 'Unduh file utuh ({size})',
      retry: 'Coba lagi',
      progressOf: 'Kemajuan',
      tooSmall: 'File ini terlalu kecil untuk dikecilkan. Kirim file aslinya saja.',
      sameAsNew: '{base} sama persis dengan file ini. Pilih versi yang lebih lama.',
      otherOlder: 'Pilih versi lama yang lain',
      ofOriginal: 'dari ukuran asli',
      identical: 'sama persis dengan aslinya',
      restored: 'sudah dibuka',
      unverified: 'File ini tidak punya sidik jari (dibuat AirOne versi lama, atau sebagian rusak), jadi tidak bisa dipastikan sama persis dengan aslinya.',
      barely: 'File ini sudah padat, jadi hampir tidak mengecil. Lebih praktis kirim file aslinya.',
      sendChanges: 'Punya versi lama? Kirim perubahannya saja',
      patchReady: 'Isinya hanya perubahan dari {base} menjadi {file}. Penerima harus sudah punya {base} yang sama persis.',
      patchNotWorth: 'Kedua versi terlalu berbeda, jadi file utuh tetap lebih baik.',
      patchTooLarge: 'Untuk mengirim perubahan di browser, kedua file harus di bawah 512 MB.',
      needsBase: 'File ini hanya berisi perubahan. Pilih versi lamanya untuk membukanya ({size}).',
      chooseBase: 'Pilih versi lama',
      wrongBase: '{base} bukan versi lama yang tepat. Harus sama, byte demi byte, dengan yang dipakai pengirim ({size}, {bytes} byte). Salinan yang diedit atau disimpan ulang tidak bisa.',
      damaged: 'File ini rusak atau terpotong, jadi tidak ada yang disimpan. Minta pengirimnya mengirim ulang.',
      unsupported: 'File ini dibuat dengan cara yang belum bisa dibuka di browser. Buka dengan aplikasi AirOne.',
      notAir: 'Ini bukan file AirOne.',
      tooLarge: 'File aslinya terlalu besar untuk dibuka di browser. Buka dengan aplikasi AirOne.',
      io: 'File tidak bisa dibaca atau hasilnya tidak bisa disimpan. Coba pilih file itu lagi.',
      crash: 'Browser kehabisan memori atau proses berhenti. Coba di komputer, atau pakai aplikasi AirOne.',
      start: 'AirOne tidak bisa berjalan di browser ini. Coba Chrome, Firefox, Edge, atau Safari versi terbaru.',
    },
    en: {
      title: 'AirOne: make files smaller, open them again exactly',
      headline: 'Make files smaller. Open them again, exactly.',
      lead: 'Everything happens on your device. No file is uploaded.',
      dropTitle: 'Drop files here',
      dropHint: '.air files are opened. Other files are made smaller.',
      choose: 'Choose files',
      small: 'Even smaller (slower)',
      typicalTitle: 'How small they usually get',
      typicalNote: 'Size of the result compared with the original, measured on 190 public files. Yours may differ. Videos and encrypted files hardly shrink.',
      howTitle: 'Why they can shrink again',
      how: 'Inside PDF, Word and ZIP files the content is already compressed in an old way. AirOne unpacks it, packs it tighter, and rebuilds it byte for byte when you open it.',
      private: 'The security settings of this page forbid it to send files to other servers.',
      waiting: 'Waiting',
      working: 'Working',
      cancel: 'Cancel',
      cancelled: 'Cancelled.',
      download: 'Download',
      downloadChanges: 'Download changes only ({size})',
      downloadWhole: 'Download whole file ({size})',
      retry: 'Try again',
      progressOf: 'Progress',
      tooSmall: 'This file is too small to shrink. Send the original.',
      sameAsNew: '{base} is exactly the same as this file. Choose an older version.',
      otherOlder: 'Choose a different older version',
      ofOriginal: 'of the original size',
      identical: 'exactly like the original',
      restored: 'opened',
      unverified: 'This file has no fingerprint (an older AirOne made it, or it is partly damaged), so it cannot be checked against the original.',
      barely: 'This file is already dense and hardly shrinks. Sending the original is simpler.',
      sendChanges: 'Have the older version? Send only the changes',
      patchReady: 'It holds only the changes from {base} to {file}. The recipient must already have exactly the same {base}.',
      patchNotWorth: 'The two versions differ too much, so the whole file is still better.',
      patchTooLarge: 'To send changes in a browser, both files must be under 512 MB.',
      needsBase: 'This file only holds changes. Choose the older version to open it ({size}).',
      chooseBase: 'Choose the older version',
      wrongBase: '{base} is not the right older version. It must be byte for byte the one the sender used ({size}, {bytes} bytes). An edited or saved-again copy will not do.',
      damaged: 'This file is damaged or cut off, so nothing was saved. Ask the sender to send it again.',
      unsupported: 'This file was made in a way the browser cannot open yet. Use the AirOne app.',
      notAir: 'This is not an AirOne file.',
      tooLarge: 'The original is too large to open in a browser. Use the AirOne app.',
      io: 'The file could not be read or the result not saved. Try choosing it again.',
      crash: 'The browser ran out of memory or the work stopped. Try a computer, or the AirOne app.',
      start: 'AirOne cannot run in this browser. Try a current Chrome, Firefox, Edge or Safari.',
    },
  };
  // Standard mode on 190 public files: docs/research/air2
  const TYPICAL = [['PDF', 68], ['Word', 67], ['PowerPoint', 66], ['Excel', 59], ['ZIP', 60], ['JPEG', 82]];
  const PATCH_LIMIT = 512 * 1024 * 1024;
  const WORTHWHILE_PATCH = 0.8;

  const $ = (selector) => document.querySelector(selector);
  let language = (navigator.language || '').toLowerCase().startsWith('id') ? 'id' : 'en';

  function el(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  }

  const fill = (template, values) =>
    template.replace(/\{(\w+)\}/g, (_, key) => {
      if (key === 'size') return size(values[key]);
      return key === 'bytes' ? values[key].toLocaleString(language) : values[key];
    });

  function size(bytes) {
    const units = ['B', 'KB', 'MB', 'GB'];
    let unit = 0;
    while (bytes >= 1000 && unit < units.length - 1) {
      bytes /= 1024;
      unit += 1;
    }
    const digits = unit === 0 || bytes >= 100 ? 0 : 1;
    return `${bytes.toLocaleString(language, { maximumFractionDigits: digits })} ${units[unit]}`;
  }

  function percent(ratio) {
    const format = (value) =>
      value.toLocaleString(language, { style: 'percent', maximumFractionDigits: value < 0.1 ? 1 : 0 });
    return ratio > 0 && ratio < 0.001 ? `<${format(0.001)}` : format(ratio);
  }

  // Texts of jobs are written again when the language changes
  const t = (key, values) => () => fill(TEXT[language][key], values || {});
  function say(node, text) {
    node.airone = text;
    node.textContent = text();
  }

  function setLanguage(next) {
    language = next;
    document.documentElement.lang = language;
    document.title = TEXT[language].title;
    for (const node of document.querySelectorAll('[data-t]')) node.textContent = TEXT[language][node.dataset.t];
    for (const node of document.querySelectorAll('*')) if (node.airone) node.textContent = node.airone();
    for (const button of document.querySelectorAll('[data-lang]')) {
      button.setAttribute('aria-pressed', String(button.dataset.lang === language));
    }
    const list = $('#typical');
    list.replaceChildren(...TYPICAL.map(([name, value]) => {
      const row = el('div', 'row');
      const track = el('dd', 'track');
      const bar = el('div', 'fill packed');
      bar.style.width = `${value}%`;
      track.append(bar);
      row.append(el('dt', '', name), track, el('dd', 'size', percent(value / 100)));
      return row;
    }));
  }

  // The wasm module and the worker are files next to the page, or inside it
  const embed = globalThis.AIRONE_EMBED;
  let compiled;
  let workerUrl;

  async function load(name) {
    const response = await fetch(name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return response;
  }

  // The worker is made from a Blob, also on a web server: only then does it have the
  // same security rules as the page
  async function compile() {
    const code = embed ? [embed.worker]
      : await Promise.all(['engine.js', 'worker.js'].map(async (name) => (await load(name)).text()));
    workerUrl = URL.createObjectURL(new Blob(code, { type: 'text/javascript' }));
    const wasm = embed ? Uint8Array.from(atob(embed.wasm), (c) => c.charCodeAt(0))
      : await (await load('airone.wasm')).arrayBuffer();
    return WebAssembly.compile(wasm);
  }

  // One after the other: every job may need much memory
  let queue = Promise.resolve();
  let cards = 0;

  // Replaces the buttons of a card, without losing the place of a keyboard user
  function showActions(card, ...nodes) {
    const hadFocus = card.node.contains(document.activeElement);
    card.actions.replaceChildren(...nodes);
    for (const control of card.actions.querySelectorAll('a, button, input')) {
      control.setAttribute('aria-describedby', card.title.id);
    }
    if (hadFocus && !card.node.contains(document.activeElement)) {
      (card.actions.querySelector('a, button, input') || card.title).focus();
    }
  }

  function button(label, onClick, quiet) {
    const node = el('button', quiet ? 'button quiet' : 'button');
    node.type = 'button';
    say(node, label);
    node.addEventListener('click', onClick);
    return node;
  }

  // Runs a job. `keep` are buttons that stay while it waits and works. Resolves to
  // null when it is cancelled, and at once, also if other jobs are still ahead.
  function run(card, message, keep = []) {
    let worker = null;
    let cancelled = false;
    let stop;
    const stopped = new Promise((resolve) => { stop = resolve; });
    const bar = el('progress');
    bar.max = 1;
    bar.setAttribute('aria-labelledby', card.title.id);
    card.status(t('waiting'));
    showActions(card, ...keep, button(t('cancel'), () => {
      cancelled = true;
      if (worker) worker.terminate();
      bar.remove();
      card.status(t('cancelled'));
      stop(null);
    }, true));

    const job = queue.then(async () => {
      if (cancelled) return null;
      const module = await compiled;
      if (cancelled) return null;
      card.node.insertBefore(bar, card.actions);
      card.status(t('working'));
      const answer = await Promise.race([stopped, new Promise((resolve) => {
        worker = new Worker(workerUrl);
        worker.onmessage = ({ data }) => {
          if (data.type === 'progress') bar.value = data.total ? data.done / data.total : 0;
          else resolve(data);
        };
        worker.onerror = () => resolve({ result: { ok: false, error: 'crash' }, blob: null });
        worker.postMessage({ module, ...message });
      })]);
      worker.terminate();
      bar.remove();
      return answer;
    }).catch(() => ({ result: { ok: false, error: 'start' }, blob: null }));
    // A cancelled job must not hold up the next one
    queue = job.then(() => {}, () => {});
    return Promise.race([stopped, job]);
  }

  function newCard(name) {
    const node = el('li', 'job');
    const title = el('h3', '', name);
    cards += 1;
    title.id = `job-${cards}`;
    title.tabIndex = -1;
    const sizes = el('div');
    const figure = el('div');
    const note = el('p', 'note');
    const actions = el('div', 'actions');
    node.append(title, sizes, figure, note, actions);
    $('#jobs').prepend(node);
    return { node, title, sizes, figure, note, actions, status: (text) => say(note, text) };
  }

  function bar(bytes, largest, packed, from) {
    const row = el('div', 'row');
    const track = el('div', 'track');
    const piece = el('div', packed ? 'fill packed' : 'fill');
    const width = `${(100 * bytes) / Math.max(largest, 1)}%`;
    const start = from === undefined ? width : `${(100 * from) / Math.max(largest, 1)}%`;
    piece.style.width = start;
    track.append(piece);
    row.append(track, el('span', 'size', size(bytes)));
    if (start !== width) requestAnimationFrame(() => requestAnimationFrame(() => { piece.style.width = width; }));
    return row;
  }

  // One address per result, however often its button is made
  const urls = new WeakMap();

  function downloadButton(blob, name, label, quiet) {
    if (!urls.has(blob)) urls.set(blob, URL.createObjectURL(blob));
    const link = el('a', quiet ? 'button quiet' : 'button');
    link.href = urls.get(blob);
    link.download = name;
    say(link, label || (() => `${TEXT[language].download} ${name}`));
    return link;
  }

  function filePicker(label, onFile) {
    const wrapper = el('label', 'button quiet');
    const text = el('span');
    say(text, label);
    const input = el('input');
    input.type = 'file';
    input.addEventListener('change', () => {
      const [file] = input.files;
      input.value = '';
      if (file) onFile(file);
    });
    wrapper.append(text, input);
    return wrapper;
  }

  function showPacked(card, file, blob) {
    const largest = Math.max(file.size, blob.size);
    card.sizes.replaceChildren(bar(file.size, largest, false), bar(blob.size, largest, true, file.size));
    // A result that is larger has no percentage worth reading
    if (blob.size >= file.size) return card.figure.replaceChildren();
    const figure = el('p', 'figure', percent(blob.size / file.size));
    const label = el('small');
    say(label, t('ofOriginal'));
    figure.append(label);
    card.figure.replaceChildren(figure);
    requestAnimationFrame(() => requestAnimationFrame(() => figure.classList.add('squeezed')));
  }

  async function pack(card, file) {
    const answer = await run(card, { job: 'pack', file, small: $('#small').checked });
    const again = () => button(t('retry'), () => pack(card, file));
    if (!answer) return showActions(card, again());
    const { result, blob } = answer;
    if (!result.ok) {
      card.status(t(TEXT.en[result.error] ? result.error : 'crash'));
      return showActions(card, again());
    }
    showPacked(card, file, blob);
    if (blob.size >= file.size && file.size < 4096) card.status(t('tooSmall'));
    else card.status(blob.size > 0.98 * file.size ? t('barely') : () => '');
    offerPatch(card, file, blob, null);
  }

  // The buttons of a finished card: the whole file, and the changes once they are made
  function offerPatch(card, file, whole, patch) {
    const name = `${file.name}.air`;
    const buttons = patch
      ? [downloadButton(patch, name, t('downloadChanges', { size: patch.size })),
        downloadButton(whole, name, t('downloadWhole', { size: whole.size }), true)]
      : [downloadButton(whole, name)];
    const picker = filePicker(t(patch ? 'otherOlder' : 'sendChanges'), async (base) => {
      // The note goes with what the card offers, so it is set after the buttons
      const keepAsIs = (reason) => {
        offerPatch(card, file, whole, patch);
        if (reason) card.status(reason);
      };
      if (file.size > PATCH_LIMIT || base.size > PATCH_LIMIT) return keepAsIs(t('patchTooLarge'));
      let same;
      try {
        same = await sameContent(file, base);
      } catch {
        return keepAsIs(t('io'));
      }
      if (same) return keepAsIs(t('sameAsNew', { base: base.name }));
      const answer = await run(card, { job: 'patch', file, base }, buttons);
      if (!answer) return keepAsIs();
      const { result, blob } = answer;
      if (result.ok && blob.size <= WORTHWHILE_PATCH * whole.size) {
        showPacked(card, file, blob);
        card.status(t('patchReady', { base: base.name, file: file.name }));
        return offerPatch(card, file, whole, blob);
      }
      const reason = result.ok || result.error === 'noPatch' ? 'patchNotWorth' : result.error;
      keepAsIs(t(TEXT.en[reason] ? reason : 'crash'));
    });
    showActions(card, ...buttons, picker);
  }

  async function sameContent(a, b) {
    if (a.size !== b.size) return false;
    const step = 4 << 20;
    for (let at = 0; at < a.size; at += step) {
      const [x, y] = await Promise.all(
        [a, b].map(async (f) => new Uint8Array(await f.slice(at, at + step).arrayBuffer())));
      if (!x.every((byte, i) => byte === y[i])) return false;
    }
    return true;
  }

  // "report.docx (1).air", as browsers name a second copy, opens as "report (1).docx"
  function restoredName(name) {
    if (!/\.air$/i.test(name) || name.length <= 4) return `${name}.out`;
    return name.slice(0, -4).replace(/^(.*)(\.[^. ()]{1,8}) (\(\d+\))$/, '$1 $3$2');
  }

  async function open(card, file, base) {
    const chooseBase = (needed) => filePicker(t('chooseBase'), (older) => {
      if (older.size !== needed) {
        return card.status(t('wrongBase', { base: older.name, size: needed, bytes: needed }));
      }
      open(card, file, older);
    });
    const needed = base && base.size;
    const again = () => (base ? chooseBase(needed) : button(t('retry'), () => open(card, file)));

    const answer = await run(card, { job: 'open', file, base });
    if (!answer) return showActions(card, again());
    const { result, blob } = answer;
    if (result.error === 'needsBase' || result.error === 'wrongBase') {
      const values = { base: base && base.name, size: result.baseSize, bytes: result.baseSize };
      card.status(t(result.error, values));
      return showActions(card, chooseBase(result.baseSize));
    }
    if (!result.ok) {
      card.status(t(TEXT.en[result.error] ? result.error : 'crash'));
      // Trying again cannot help with a file that is damaged or of another kind
      return showActions(card, ...(['io', 'crash', 'start'].includes(result.error) ? [again()] : []));
    }
    const largest = Math.max(file.size, blob.size);
    card.sizes.replaceChildren(bar(file.size, largest, true), bar(blob.size, largest, false, file.size));
    const figure = el('p', 'figure', size(blob.size));
    const label = el('small');
    say(label, t(result.verified ? 'identical' : 'restored'));
    figure.append(label);
    card.figure.replaceChildren(figure);
    card.status(result.verified ? () => '' : t('unverified'));
    showActions(card, downloadButton(blob, restoredName(file.name)));
  }

  async function add(file) {
    const card = newCard(file.name);
    let head;
    try {
      head = new Uint8Array(await file.slice(0, 10).arrayBuffer());
    } catch {
      return card.status(t('io'));
    }
    if (AirOne.kindOf(head) !== 'other') open(card, file);
    else if (/\.air$/i.test(file.name)) card.status(t('notAir'));
    else pack(card, file);
  }

  function fail() {
    const problem = $('#problem');
    say(problem, t('start'));
    problem.hidden = false;
    $('#drop').hidden = true;
  }

  for (const button of document.querySelectorAll('[data-lang]')) {
    button.addEventListener('click', () => setLanguage(button.dataset.lang));
  }
  setLanguage(language);

  $('#pick').addEventListener('change', (event) => {
    for (const file of event.target.files) add(file);
    event.target.value = '';
  });
  // A file dropped anywhere must not make the browser leave the page
  const drop = $('#drop');
  let depth = 0;
  const hasFiles = (event) => event.dataTransfer && [...event.dataTransfer.types].includes('Files');
  addEventListener('dragenter', (e) => { if (hasFiles(e)) { depth += 1; drop.classList.add('over'); } });
  addEventListener('dragleave', (e) => { if (hasFiles(e) && --depth <= 0) { depth = 0; drop.classList.remove('over'); } });
  addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    drop.classList.remove('over');
    for (const file of e.dataTransfer.files) add(file);
  });

  try {
    compiled = compile();
    compiled.catch(fail);
  } catch {
    fail();
  }
})();
