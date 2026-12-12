'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const [gallery, portable, serverUrl, output, browserTools] = process.argv.slice(2);
const {chromium} = require(path.resolve(browserTools, 'node_modules/playwright-core'));

const sha = data => crypto.createHash('sha256').update(data).digest('hex');

async function inspectGallery(browser, folder, limit, errors) {
  const page = await browser.newPage({viewport: {width: 1320, height: 900}});
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(pathToFileURL(path.join(folder, 'index.html')).href);
  const decoded = {};
  for (const split of ['extra', 'legacy']) {
    await page.selectOption('#split', split);
    const ids = await page.locator('#frame option').evaluateAll(options => options.map(o => o.value));
    if (limit) assert.equal(ids.length, limit);
    else assert(ids.length >= 5 && ids.length < 91);
    for (const id of ids) {
      await page.selectOption('#frame', id);
      for (const view of ['rgb', 'roi', 'depth', 'error']) {
        await page.selectOption('#display', view);
        const source = await page.locator('#panel').evaluate(async image => {
          await image.decode();
          return [image.getAttribute('src'), image.naturalWidth];
        });
        assert.deepEqual(source, [`frames/${split}/${id}_${view}.webp`, 1280]);
      }
    }
    decoded[split] = ids.length * 4;
  }
  await page.selectOption('#split', 'extra');
  await page.selectOption('#display', 'rgb');
  await page.locator('#panel').evaluate(image => image.decode());
  if (limit) await page.screenshot({path: path.join(output, 'fixed_camera.png')});
  const video = await page.locator('video').evaluate(async element => {
    if (element.readyState < 2) {
      await Promise.race([
        new Promise((resolve, reject) => {
          element.addEventListener('loadeddata', resolve, {once: true});
          element.addEventListener('error', () => reject(Error(element.error.message)), {once: true});
        }),
        new Promise((_, reject) => setTimeout(() => reject(Error('MP4 load timed out')), 10000)),
      ]);
    }
    element.currentTime = 27;
    await new Promise(resolve => element.addEventListener('seeked', resolve, {once: true}));
    return {width: element.videoWidth, height: element.videoHeight, duration: element.duration,
            seeked: element.currentTime};
  });
  assert.deepEqual(video, {width: 1280, height: 720, duration: 28, seeked: 27});
  await page.close();
  return {decoded, video};
}

async function canvasDigest(viewer, file) {
  const data = await viewer.evaluate(async () => {
    window.viewer.step(0);
    await new Promise(resolve => setTimeout(resolve, 200));
    window.viewer.step(0);
    return document.querySelector('#viewport canvas').toDataURL();
  });
  assert(data.startsWith('data:image/png;base64,'));
  const image = Buffer.from(data.split(',')[1], 'base64');
  assert(image.length > 3500, 'Viewer canvas is blank');
  if (file) await fs.writeFile(path.join(output, file), image);
  return sha(image);
}

async function inspectViewer(browser, errors) {
  const server = new URL(serverUrl);
  const transfers = [];
  const viewer = await browser.newPage({viewport: {width: 1024, height: 768}});
  await viewer.addInitScript(() => { window.manualCapture = true; });
  viewer.on('pageerror', error => errors.push(error.message));
  viewer.on('console', message => {
    if (message.type() === 'error') errors.push(message.text());
  });
  viewer.on('response', response => {
    const url = new URL(response.url());
    if (url.pathname.endsWith('.ply')) transfers.push({path: url.pathname, status: response.status(),
                                                       bytes: Number(response.headers()['content-length'])});
  });
  const options = 'allowSoftware=1&quality=high&guided=1&capture&benchmark&fixedResolution&resolution=0.4';
  await viewer.goto(`${server.origin}/viewer/?manifest=/T2/scene.json,/T3/scene.json&${options}`,
                    {waitUntil: 'domcontentloaded'});
  const models = [];
  for (const [n, arm] of ['T2', 'T3'].entries()) {
    const scene = JSON.parse(await fs.readFile(path.join(gallery, arm, 'scene.json')));
    assert(scene.preferred_model.full_sh && scene.preferred_model.sh_degree === 3);
    if (n) await viewer.locator('#scenes button').nth(n).click();
    await viewer.waitForFunction(count => window.viewerReady && window.viewer.state.gaussianCount === count,
                                 scene.gaussian_count, {timeout: 120000});
    const start = await viewer.evaluate(() => {
      window.viewer.referenceView();
      return window.viewer.state;
    });
    assert.equal(new URL(start.assetUrl).pathname, `/${arm}/gaussians.ply`);
    const first = await canvasDigest(viewer, `${arm}_viewer.png`);
    const moved = await viewer.evaluate(() => {
      window.viewer.moveBy([.08, 0, 0], 4);
      return window.viewer.state;
    });
    assert(Math.hypot(...start.position.map((x, i) => x-moved.position[i])) >= .02);
    const second = await canvasDigest(viewer, `${arm}_moved.png`);
    assert.notEqual(first, second);
    if (arm === 'T3') {
      await viewer.keyboard.press('v');
      await viewer.waitForFunction(() => window.viewerReady && window.viewer.state.ready &&
                                           window.viewer.state.representation === 'points', null, {timeout: 120000});
      const points = await viewer.evaluate(() => window.viewer.state);
      assert.equal(new URL(points.assetUrl).pathname, '/T3/cloud.ply');
      assert.notEqual(await canvasDigest(viewer, 'T3_seed_points.png'), second);
    }
    models.push({arm, count: start.gaussianCount, shDegree: scene.preferred_model.sh_degree, position: start.position,
                 moved: moved.position, startSha256: first, movedSha256: second});
  }
  await viewer.goto(`${server.origin}/viewer/?manifest=/T3/visible_scene.json&${options}`,
                    {waitUntil: 'domcontentloaded'});
  await viewer.waitForFunction(() => window.viewerReady && window.viewer.state.gaussianCount > 0, null,
                               {timeout: 120000});
  await viewer.keyboard.press('v');
  await viewer.waitForFunction(() => window.viewerReady && window.viewer.state.ready &&
                                       window.viewer.state.representation === 'points', null, {timeout: 120000});
  const points = await viewer.evaluate(() => window.viewer.state);
  assert.equal(new URL(points.assetUrl).pathname, '/T3/visible_depth.ply');
  const visibleSha256 = await canvasDigest(viewer, 'T3_visible_depth_points.png');
  for (const asset of ['/T2/gaussians.ply', '/T3/gaussians.ply', '/T3/cloud.ply', '/T3/visible_depth.ply']) {
    const stats = await fs.stat(path.join(gallery, asset.slice(1)));
    assert(transfers.some(t => t.path === asset && t.status === 200 && t.bytes === stats.size));
  }
  const renderer = await viewer.evaluate(() => window.viewerDevice);
  await viewer.close();
  return {models, transfers, visibleSha256, renderer};
}

async function main() {
  await fs.mkdir(output);
  const browser = await chromium.launch({
    executablePath: path.resolve(browserTools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const errors = [];
  try {
    const full = await inspectGallery(browser, gallery, 91, errors);
    const compact = await inspectGallery(browser, portable, 0, errors);
    const viewer = await inspectViewer(browser, errors);
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(output, 'browser_receipt.json'),
      JSON.stringify({passed: true, full, portable: compact, viewer, errors}, null, 2) + '\n');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
