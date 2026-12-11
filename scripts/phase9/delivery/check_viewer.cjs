'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const [url, output, browserTools] = process.argv.slice(2);
const {chromium} = require(path.resolve(browserTools, 'node_modules/playwright-core'));

async function main() {
  await fs.mkdir(output, {recursive: true});
  const browser = await chromium.launch({
    executablePath: path.resolve(browserTools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  try {
    const page = await browser.newPage({viewport: {width: 1280, height: 900}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const response = await page.goto(url, {waitUntil: 'domcontentloaded'});
    assert.equal(response.status(), 200);
    const links = await page.locator('main a[href]').evaluateAll(nodes => nodes.map(a => a.href));
    for (const href of new Set(links)) {
      const status = await page.request.head(href);
      assert.equal(status.status(), 200, href);
    }
    await page.locator('main img').evaluateAll(images => Promise.all(images.map(img => {
      img.loading = 'eager';
      return img.decode();
    })));
    const durations = {};
    const videoButtons = page.locator('button[data-video]');
    for (const button of await videoButtons.all()) {
      await button.click();
      const file = await button.getAttribute('data-video');
      await page.waitForFunction(name => {
        const player = document.querySelector('#long');
        return player.currentSrc.endsWith('/' + name) && player.readyState >= 2;
      }, file, {timeout: 60000});
      const video = await page.locator('#long').evaluate(player =>
        ({duration: player.duration, width: player.videoWidth, height: player.videoHeight}));
      assert(video.duration >= 60 && video.duration <= 120 && video.width === 1920 && video.height === 1080);
      durations[file] = video;
    }
    const paired = await page.locator('video[src="tum_engineering_compare.mp4"]').evaluate(async player => {
      player.preload = 'auto';
      if (player.readyState < 2) {
        await new Promise((resolve, reject) => {
          player.addEventListener('loadeddata', resolve, {once: true});
          player.addEventListener('error', reject, {once: true});
          player.load();
        });
      }
      return {duration: player.duration, width: player.videoWidth, height: player.videoHeight};
    });
    assert(paired.duration >= 20 && paired.duration < 21 && paired.width === 1280);
    await videoButtons.first().click();
    await page.screenshot({path: path.join(output, 'landing.png')});

    const view = new URL(await page.locator('#viewer-link').getAttribute('href'), url);
    for (const [key, value] of Object.entries({allowSoftware:'1', capture:'1', benchmark:'1',
                                              fixedResolution:'1', resolution:'0.4'})) {
      view.searchParams.set(key,value);
    }
    const viewer = await browser.newPage({viewport: {width: 960, height: 720}});
    viewer.on('pageerror', error => errors.push(error.message));
    await viewer.addInitScript(() => {window.manualCapture = true;});
    await viewer.goto(view.href, {waitUntil: 'domcontentloaded'});
    const representations = [];
    for (const [i, count] of [694948, 906517].entries()) {
      if (i) await viewer.locator('#scenes button').nth(i).click();
      await viewer.waitForFunction(n => window.viewerReady && window.viewer.state.gaussianCount === n,
                                   count, {timeout:120000});
      representations.push({arm: i + 1, gaussians: count});
      await viewer.keyboard.press('v');
      await viewer.waitForFunction(() => window.viewerReady && window.viewer.state.representation === 'points',
                                   undefined, {timeout:120000});
      representations[i].cloud = await viewer.evaluate(() => window.viewer.state.representation);
    }
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(output, 'browser_receipt.json'), JSON.stringify({
      page: url, distinctLocalLinks: new Set(links).size, nativeVideoSelectors: durations,
      pairedVideo: paired, models: representations, pageErrors: errors,
    },null,2) + '\n');
  } finally {
    await browser.close();
  }
}

main().catch(error => {console.error(error); process.exitCode = 1;});
