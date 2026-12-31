// The built page in a real browser, both ways it is delivered: one file opened from
// disk, and a folder on a web server. Needs web/dist, Playwright, and PYTHON with AirOne.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { after, before, test } from 'node:test';
import { pathToFileURL } from 'node:url';

const { chromium } = createRequire(import.meta.url)('playwright');
const here = import.meta.dirname;
const dist = join(here, '../dist');
const dir = mkdtempSync(join(tmpdir(), 'airone-page-'));
execFileSync(process.env.PYTHON || 'python3', ['-B', join(here, 'fixtures.py'), dir]);
const file = (name) => readFileSync(join(dir, name));

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css',
  '.wasm': 'application/wasm', '.woff2': 'font/woff2' };
const server = createServer((request, response) => {
  const name = request.url === '/' ? 'index.html' : request.url.slice(1);
  try {
    if (name.includes('..')) throw new Error('outside');
    const body = readFileSync(join(dist, 'site', name));
    response.writeHead(200, { 'content-type': TYPES[extname(name)] || 'application/octet-stream' });
    response.end(body);
  } catch {
    response.writeHead(404).end();
  }
});

let browser;
let siteUrl;
before(async () => {
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  siteUrl = `http://127.0.0.1:${server.address().port}/`;
  browser = await chromium.launch();
});
after(async () => {
  await browser?.close();
  server.close();
  rmSync(dir, { recursive: true, force: true });
});

async function visit(url, options = {}) {
  const context = await browser.newContext({ locale: 'id-ID', acceptDownloads: true, ...options });
  const page = await context.newPage();
  page.setDefaultTimeout(20_000);
  const problems = [];
  const requests = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push(m.text()); });
  page.on('pageerror', (error) => problems.push(String(error)));
  page.on('request', (request) => requests.push(request.url()));
  await page.goto(url);
  return { context, page, problems, requests };
}

async function download(page, card, label) {
  const links = card.locator('a[download]');
  const [event] = await Promise.all([
    page.waitForEvent('download'),
    (label ? links.filter({ hasText: label }) : links).click(),
  ]);
  return { name: event.suggestedFilename(), data: readFileSync(await event.path()) };
}

const newest = (page) => page.locator('#jobs > li').first();
const done = (card) => card.locator('a[download]').waitFor({ timeout: 30_000 });

for (const [label, url] of [
  ['one file from disk', () => pathToFileURL(join(dist, 'airone.html')).href],
  ['website', () => siteUrl],
]) {
  test(`${label}: shrink, send changes, open again`, async () => {
    const { context, page, problems, requests } = await visit(url());

    await page.locator('#pick').setInputFiles(join(dir, 'new.docx'));
    let card = newest(page);
    await done(card);
    const whole = await download(page, card);
    assert.equal(whole.name, 'new.docx.air');
    assert.ok(whole.data.length < file('new.docx').length);

    await card.locator('.actions input[type=file]').setInputFiles(join(dir, 'old.docx'));
    await card.getByText('Isinya hanya perubahan dari old.docx').waitFor({ timeout: 30_000 });
    const patch = await download(page, card, 'Unduh perubahan saja');
    assert.ok(patch.data.length < whole.data.length / 2, `${patch.data.length} bytes`);

    writeFileSync(join(dir, 'web-patch.air'), patch.data);
    await page.locator('#pick').setInputFiles(join(dir, 'web-patch.air'));
    card = newest(page);
    await card.getByText('hanya berisi perubahan').waitFor({ timeout: 30_000 });
    await card.locator('.actions input[type=file]').setInputFiles(join(dir, 'notes.txt'));
    await card.getByText('notes.txt bukan versi lama yang tepat').waitFor();
    await card.getByText('byte demi byte').waitFor();
    await card.locator('.actions input[type=file]').setInputFiles(join(dir, 'old.docx'));
    await done(card);
    const restored = await download(page, card);
    assert.equal(restored.name, 'web-patch');
    assert.ok(restored.data.equals(file('new.docx')));
    await card.getByText('sama persis dengan aslinya').waitFor();

    assert.deepEqual(problems, []);
    const foreign = requests.filter((r) => !/^(file|blob|data):/.test(r) && !r.startsWith(siteUrl));
    assert.deepEqual(foreign, []);
    await context.close();
  });

  test(`${label}: several files, a damaged one, and a foreign .air`, async () => {
    const { context, page, problems } = await visit(url());
    const damaged = Buffer.from(file('old.docx.air'));
    damaged[damaged.length - 40] ^= 4;
    writeFileSync(join(dir, 'damaged.air'), damaged);
    writeFileSync(join(dir, 'other.air'), 'not ours');
    await page.locator('#pick').setInputFiles(
      ['old.docx.air', 'damaged.air', 'other.air', 'random.bin', 'empty.txt'].map((n) => join(dir, n)));
    const card = (name) => page.locator('#jobs > li').filter({ has: page.locator(`h3:text-is("${name}")`) });
    await card('old.docx.air').locator('a[download]').waitFor({ timeout: 30_000 });
    await card('damaged.air').getByText('rusak').waitFor({ timeout: 30_000 });
    assert.equal(await card('damaged.air').locator('a[download]').count(), 0);
    await card('other.air').getByText('bukan file AirOne').waitFor();
    await card('random.bin').getByText('sudah padat').waitFor({ timeout: 30_000 });
    await card('empty.txt').locator('a[download]').waitFor({ timeout: 30_000 });
    assert.ok((await download(page, card('old.docx.air'))).data.equals(file('old.docx')));
    assert.deepEqual(problems, []);
    await context.close();
  });
}

test('switches language, also for finished jobs', async () => {
  const { context, page } = await visit(siteUrl);
  await page.locator('#pick').setInputFiles(join(dir, 'notes.txt'));
  await done(newest(page));
  await page.getByRole('button', { name: 'English' }).click();
  await page.getByRole('heading', { level: 1, name: /Make files smaller/ }).waitFor();
  await newest(page).getByText('Download notes.txt.air').waitFor();
  await newest(page).getByText('of the original size').waitFor();
  await context.close();
});

test('takes dropped files', async () => {
  const { context, page } = await visit(siteUrl);
  const transfer = await page.evaluateHandle(() => {
    const data = new DataTransfer();
    data.items.add(new File(['halo '.repeat(5000)], 'jatuh.txt'));
    return data;
  });
  await page.dispatchEvent('body', 'dragenter', { dataTransfer: transfer });
  assert.ok(await page.locator('#drop.over').count());
  await page.dispatchEvent('body', 'drop', { dataTransfer: transfer });
  await done(newest(page));
  assert.equal(await page.locator('#drop.over').count(), 0);
  await context.close();
});

test('cancels a job and goes on with the next one', async () => {
  const { context, page } = await visit(siteUrl);
  const big = join(dir, 'big.txt');
  writeFileSync(big, Buffer.alloc(40 << 20, 'abcdefghij klmnop\n'));
  await page.locator('#small').check();
  await page.locator('#pick').setInputFiles([big]);
  await newest(page).getByRole('button', { name: 'Batalkan' }).click();
  await newest(page).getByText('Dibatalkan.').waitFor();
  await page.locator('#pick').setInputFiles(join(dir, 'notes.txt'));
  await done(newest(page));
  await context.close();
});

test('fits a phone, in light and dark', async () => {
  for (const [name, colorScheme, viewport] of [
    ['desktop', 'light', { width: 1100, height: 900 }],
    ['phone', 'dark', { width: 360, height: 760 }],
  ]) {
    const { context, page } = await visit(siteUrl, { colorScheme, viewport });
    await page.locator('#pick').setInputFiles([join(dir, 'new.docx'), join(dir, 'old.docx.air')]);
    await page.locator('#jobs a[download]').nth(1).waitFor({ timeout: 30_000 });
    await page.waitForTimeout(1200);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.equal(overflow, 0, `${name} scrolls sideways`);
    if (process.env.SCREENSHOTS) {
      await page.screenshot({ path: join(process.env.SCREENSHOTS, `${name}.png`), fullPage: true });
    }
    await context.close();
  }
});

const cardNamed = (page, name) =>
  page.locator('#jobs > li').filter({ has: page.locator(`h3:text-is("${name}")`) });
const olderPicker = (card) => card.locator('.actions input[type=file]');
const bigText = () => {
  const path = join(dir, 'big.txt');
  writeFileSync(path, Buffer.alloc(60 << 20, 'abcdefghij klmnop\n'));
  return path;
};

test('keeps the download while a second job waits, and after cancelling', async () => {
  const { context, page } = await visit(siteUrl);
  await page.locator('#pick').setInputFiles(join(dir, 'new.docx'));
  const card = cardNamed(page, 'new.docx');
  await done(card);
  await page.locator('#small').check();
  await page.locator('#pick').setInputFiles(bigText());
  await olderPicker(card).setInputFiles(join(dir, 'old.docx'));
  await card.getByText('Menunggu giliran').waitFor();
  assert.equal(await card.locator('a[download]').count(), 1, 'download gone while waiting');
  await card.getByRole('button', { name: 'Batalkan' }).click();
  await card.getByText('Dibatalkan.').waitFor();
  assert.equal(await card.locator('a[download]').count(), 1);
  // At once, not when the big job ends
  assert.equal(await olderPicker(card).count(), 1);
  assert.equal(await page.evaluate(() => document.activeElement === document.body), false, 'focus lost');
  await context.close();
});

test('refuses the same file as older version, and keeps the whole file after a patch', async () => {
  const { context, page } = await visit(siteUrl);
  await page.locator('#pick').setInputFiles(join(dir, 'new.docx'));
  const card = cardNamed(page, 'new.docx');
  await done(card);
  await olderPicker(card).setInputFiles(join(dir, 'new.docx'));
  await card.getByText('sama persis dengan file ini').waitFor();
  await olderPicker(card).setInputFiles(join(dir, 'old.docx'));
  await card.getByText('perubahan dari old.docx').waitFor({ timeout: 30_000 });
  assert.equal(await card.locator('a[download]').count(), 2);
  await card.getByText('Unduh perubahan saja').waitFor();
  await card.getByText('Unduh file utuh').waitFor();
  assert.equal(await olderPicker(card).count(), 1);
  await context.close();
});

test('offers to try again after cancelling', async () => {
  const { context, page } = await visit(siteUrl);
  await page.locator('#small').check();
  await page.locator('#pick').setInputFiles(bigText());
  const card = newest(page);
  await card.getByRole('button', { name: 'Batalkan' }).click();
  await card.getByText('Dibatalkan.').waitFor();
  await page.locator('#small').uncheck();
  await card.getByRole('button', { name: 'Coba lagi' }).click();
  await done(card);

  // Opening a patch can be cancelled and the older version chosen again
  await page.locator('#pick').setInputFiles(join(dir, 'patch.air'));
  const patch = cardNamed(page, 'patch.air');
  await olderPicker(patch).waitFor();
  await page.locator('#small').check();
  await page.locator('#pick').setInputFiles(bigText());
  await olderPicker(patch).setInputFiles(join(dir, 'old.docx'));
  await patch.getByRole('button', { name: 'Batalkan' }).click();
  await patch.getByText('Dibatalkan.').waitFor();
  assert.equal(await olderPicker(patch).count(), 1);
  await context.close();
});

test('names a second copy so that it still opens with its program', async () => {
  const { context, page } = await visit(siteUrl);
  writeFileSync(join(dir, 'old.docx (1).air'), file('old.docx.air'));
  await page.locator('#pick').setInputFiles(join(dir, 'old.docx (1).air'));
  await done(newest(page));
  assert.equal((await download(page, newest(page))).name, 'old (1).docx');
  await context.close();
});

test('gives no absurd percentage for tiny files', async () => {
  const { context, page } = await visit(siteUrl);
  writeFileSync(join(dir, 'catatan.txt'), 'halo semua\n');
  for (const name of ['empty.txt', 'catatan.txt']) {
    await page.locator('#pick').setInputFiles(join(dir, name));
    const card = cardNamed(page, name);
    await done(card);
    await card.getByText('terlalu kecil').waitFor();
    assert.doesNotMatch(await card.innerText(), /%/);
  }
  await context.close();
});

test('uses the language for the tab title', async () => {
  const { context, page } = await visit(siteUrl);
  assert.match(await page.title(), /kecilkan file/);
  await page.getByRole('button', { name: 'English' }).click();
  assert.match(await page.title(), /make files smaller/);
  await context.close();
});

for (const [label, url] of [
  ['one file from disk', () => pathToFileURL(join(dist, 'airone.html')).href],
  ['website', () => siteUrl],
]) {
  test(`${label}: neither a form nor the worker can send a file elsewhere`, async () => {
    let received = 0;
    const other = createServer((request, response) => { received += 1; response.end('ok'); });
    await new Promise((up) => other.listen(0, '127.0.0.1', up));
    const target = `http://127.0.0.1:${other.address().port}/`;
    const { context, page } = await visit(url());
    const workers = [];
    page.on('worker', (worker) => workers.push(worker.url()));
    await page.locator('#pick').setInputFiles(join(dir, 'notes.txt'));
    await done(newest(page));
    // A worker takes its rules from the page only if it was made from a Blob
    assert.ok(workers.length > 0 && workers.every((w) => w.startsWith('blob:')), String(workers));
    await page.evaluate((action) => {
      const form = Object.assign(document.createElement('form'), { action, method: 'post' });
      document.body.append(form);
      form.submit();
    }, target);
    await page.waitForTimeout(500);
    assert.equal(received, 0);
    await context.close();
    other.close();
  });
}
