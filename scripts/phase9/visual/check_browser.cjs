'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const [gallery, serverUrl, output, browserTools] = process.argv.slice(2);
const {chromium} = require(path.resolve(browserTools, 'node_modules/playwright-core'));

async function main() {
  await fs.mkdir(output);
  const browser = await chromium.launch({
    executablePath: path.resolve(browserTools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const errors = [];
  try {
    const page = await browser.newPage({viewport: {width: 720, height: 540}});
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(pathToFileURL(path.join(gallery, 'index.html')).href);
    const faces = await page.locator('#frame option').evaluateAll(options => options.map(o => o.value));
    for (const camera of faces) {
      await page.selectOption('#frame', camera);
      for (const type of ['rgb', 'roi', 'depth']) {
        await page.selectOption('#display', type);
        await page.locator('#panel').evaluate(image => image.decode());
      }
    }
    await page.selectOption('#frame', '047');
    await page.selectOption('#display', 'rgb');
    await page.locator('#panel').evaluate(image => image.decode());
    await page.screenshot({path: path.join(output, 'fixed_camera_gallery.png')});
    const expected = await Promise.all(['T1', 'T2'].map(async arm => {
      const manifest = JSON.parse(await fs.readFile(path.join(gallery, arm, 'scene.json')));
      return manifest.gaussian_count;
    }));
    const results = [];
    const viewer = await browser.newPage({viewport: {width: 1024, height: 768}});
    await viewer.addInitScript(() => { window.manualCapture = true; });
    viewer.on('pageerror', error => errors.push(error.message));
    viewer.on('console', message => {
      if (message.type() === 'error') errors.push(message.text());
    });
    const plyTransfers = [];
    viewer.on('response', response => {
      if (response.url().endsWith('gaussians.ply')) plyTransfers.push([response.url(), response.status()]);
    });
    await viewer.goto(`${serverUrl}/viewer/?manifest=/T1/scene.json,/T2/scene.json&allowSoftware=1&quality=high&guided=1&capture&benchmark&fixedResolution&resolution=0.4`,
                      {waitUntil: 'domcontentloaded'});
    async function saveCanvas(file) {
      const value = await viewer.evaluate(async () => {
        window.viewer.step(0);
        await new Promise(resolve => setTimeout(resolve, 200));
        window.viewer.step(0);
        return document.querySelector('#viewport canvas').toDataURL();
      });
      assert(value.startsWith('data:image/png;base64,'));
      const image = Buffer.from(value.split(',')[1], 'base64');
      assert(image.length > 3500, 'Gaussian viewer canvas is blank');
      await fs.writeFile(path.join(output, file), image);
      return image;
    }
    for (const [index, arm] of ['T1', 'T2'].entries()) {
      if (index > 0) await viewer.locator('#scenes button').nth(index).click();
      await viewer.waitForFunction(count => window.viewerReady && window.viewer.state.gaussianCount === count,
                                   expected[index], {timeout: 120000});
      const start = await viewer.evaluate(() => {
        window.viewer.referenceView();
        return window.viewer.state;
      });
      await viewer.waitForTimeout(500);
      const first = await saveCanvas(`${arm}_viewer.png`);
      const moved = await viewer.evaluate(() => {
        window.viewer.moveBy([.08, 0, 0], 4);
        return window.viewer.state;
      });
      assert(Math.hypot(...start.position.map((x, i) => x-moved.position[i])) >= .02);
      await viewer.waitForTimeout(500);
      const second = await saveCanvas(`${arm}_moved.png`);
      assert.notEqual(crypto.createHash('sha256').update(first).digest('hex'),
                      crypto.createHash('sha256').update(second).digest('hex'));
      results.push({arm, start, moved});
    }
    assert.equal(plyTransfers.length, 2);
    assert(plyTransfers.every(([, status]) => status === 200));
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(output, 'browser_receipt.json'),
      JSON.stringify({gallery_camera_count: faces.length, gallery_decoded_images: faces.length * 3, errors,
                      scene_count: results.length, plyTransfers, results}, null, 2) + '\n');
  } finally {
    await browser.close();
  }
}

main().catch(error => {console.error(error); process.exitCode = 1;});
