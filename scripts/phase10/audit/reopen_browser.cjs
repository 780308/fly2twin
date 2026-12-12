'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const [tools, packageUrl, viewerPath, output] = process.argv.slice(2);
const {chromium} = require(path.resolve(tools, 'node_modules/playwright-core'));

function waitForLoadingOverlay(viewer) {
  return viewer.waitForFunction(() => {
    const overlay = document.getElementById('loading');
    return overlay?.classList.contains('done') && Number(getComputedStyle(overlay).opacity) === 0;
  }, undefined, {timeout: 30000});
}

async function check() {
  const origin = new URL(packageUrl).origin;
  const browser = await chromium.launch({
    executablePath: path.resolve(tools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  const context = await browser.newContext({viewport: {width: 1200, height: 860}});
  const external = new Set();
  const errors = [];
  await context.route('**/*', route => {
    const candidate = new URL(route.request().url());
    if (candidate.origin === origin || ['data:', 'blob:'].includes(candidate.protocol)) return route.continue();
    external.add(candidate.href);
    return route.abort();
  });
  try {
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    const root = await page.goto(packageUrl, {waitUntil: 'domcontentloaded'});
    assert.equal(root.status(), 200);
    const localLinks = await page.locator('a[href]').evaluateAll(links =>
      [...new Set(links.map(link => link.href).filter(href => href.startsWith(location.origin + '/')))]);
    for (const href of localLinks) {
      const response = await context.request.head(href);
      assert(response.ok(), `${response.status()} ${href}`);
    }
    const images = await page.locator('img[src]').evaluateAll(async list => {
      await Promise.all(list.map(image => {image.loading = 'eager'; return image.decode();}));
      return list.map(image => ({src: image.currentSrc, width: image.naturalWidth, height: image.naturalHeight}));
    });
    const videos = [];
    for (const player of await page.locator('video').all()) {
      const info = await player.evaluate(async element => {
        element.preload = 'auto';
        element.muted = true;
        if (!element.currentSrc && !element.querySelector('source') && !element.getAttribute('src')) return null;
        await element.play();
        await new Promise(resolve => setTimeout(resolve, 650));
        element.pause();
        return {src: element.currentSrc, width: element.videoWidth, height: element.videoHeight,
                duration_s: element.duration, playback_s: element.currentTime};
      });
      if (!info) continue;
      assert(info.playback_s > .35 && info.width > 0 && info.height > 0 && Number.isFinite(info.duration_s));
      videos.push(info);
    }
    const nativeButtons = await page.locator('#videos button[data-file]').all();
    for (const button of nativeButtons) {
      const selected = await button.getAttribute('data-file');
      await button.click();
      await page.waitForFunction(name => {
        const player = document.querySelector('#movie');
        return player?.readyState >= 2 && new URL(player.currentSrc).pathname.endsWith(`/${name}.mp4`);
      }, selected, {timeout: 30000});
      const playback = await page.locator('#movie').evaluate(async player => {
        player.muted = true;
        const before = player.currentTime;
        await player.play();
        await new Promise(resolve => setTimeout(resolve, 650));
        player.pause();
        return {src: player.currentSrc, width: player.videoWidth, height: player.videoHeight,
                duration_s: player.duration, played_s: player.currentTime - before};
      });
      assert(playback.played_s > .35 && playback.width === 1920 && playback.height === 1080
             && Number.isFinite(playback.duration_s));
      assert.equal(await button.getAttribute('aria-pressed'), 'true');
      videos.push(playback);
    }
    if (nativeButtons.length) await nativeButtons[0].click();
    const fixedCameras = [];
    const frames = page.locator('#frame');
    if (await frames.count() && await page.locator('#detail-img').count()) {
      const ids = await frames.locator('option').evaluateAll(nodes => nodes.map(node => node.value));
      for (const id of ids) {
        await frames.selectOption(id);
        const images = await page.locator('#photo, #old, #new, #detail-img').evaluateAll(async refs => {
          await Promise.all(refs.map(image => image.decode()));
          return refs.map(image => ({src: image.currentSrc, width: image.naturalWidth, height: image.naturalHeight}));
        });
        assert.equal(images.length, 4);
        assert(images.every(entry => entry.width > 0 && entry.height > 0 && entry.src.includes(id)));
        fixedCameras.push({id, images});
      }
      await frames.selectOption(ids[0]);
      await page.locator('#fixed details summary').click();
    }
    const comparedModels = [];
    const modelMenu = page.locator('#arm');
    if (await modelMenu.count()) {
      const ids = await modelMenu.locator('option').evaluateAll(nodes => nodes.map(node => node.value));
      for (const id of ids) {
        await modelMenu.selectOption(id);
        const selected = await page.locator('#new').evaluate(async image => {
          await image.decode();
          return {src: image.currentSrc, width: image.naturalWidth, height: image.naturalHeight};
        });
        assert(selected.src.endsWith(`_${id}.webp`) && selected.width === 640 && selected.height === 480);
        comparedModels.push({id, ...selected});
      }
      await modelMenu.selectOption(ids[0]);
    }
    const nativeCameras = [];
    const nativeMenu = page.locator('#native-frame');
    if (await nativeMenu.count()) {
      const ids = await nativeMenu.locator('option').evaluateAll(nodes => nodes.map(node => node.value));
      for (const id of ids) {
        await nativeMenu.selectOption(id);
        const selected = await page.locator('#native-img').evaluate(async image => {
          await image.decode();
          return {src: image.currentSrc, width: image.naturalWidth, height: image.naturalHeight};
        });
        assert(selected.src.includes(id) && selected.width > 0 && selected.height > 0);
        assert.equal(await page.locator('#native-link').evaluate(link => link.href), selected.src);
        nativeCameras.push({id, ...selected});
      }
      await nativeMenu.selectOption(ids[0]);
    }
    await fs.mkdir(output, {recursive: true});
    await page.screenshot({path: path.join(output, 'landing.png')});
    const url = new URL(viewerPath, packageUrl);
    for (const [key, value] of Object.entries({
      allowSoftware: '1', capture: '1', benchmark: '1', fixedResolution: '1', resolution: '.4',
      quality: 'high', guided: '0', noBackdrop: '1',
    })) url.searchParams.set(key, value);
    const viewer = await context.newPage();
    await viewer.setViewportSize({width: 768, height: 576});
    viewer.on('pageerror', error => errors.push(error.message));
    await viewer.addInitScript(() => {window.manualCapture = true;});
    const response = await viewer.goto(url.href, {waitUntil: 'domcontentloaded'});
    assert.equal(response.status(), 200);
    const models = [];
    const entries = (url.searchParams.get('manifest') || 'scene.json').split(',');
    const assetFor = file => new URL(file, url).href;
    for (const [index, entry] of entries.entries()) {
      const manifestUrl = assetFor(entry);
      const manifestResponse = await context.request.get(manifestUrl);
      assert(manifestResponse.ok(), manifestUrl);
      const manifest = await manifestResponse.json();
      const expectedPly = new URL(manifest.preferred_model.path, manifestUrl).href;
      const expectedCloud = new URL(manifest.cloud, manifestUrl).href;
      assert.equal(manifest.preferred_model.full_sh, true);
      assert.equal(manifest.preferred_model.sh_degree, 3);
      assert.match(expectedPly, /\.ply$/);
      assert.match(expectedCloud, /\.ply$/);
      if (index) await viewer.locator('#scenes button').nth(index).click();
      await viewer.waitForFunction(([model, count]) => {
        return window.viewerReady && window.viewer.state.representation === 'splat' &&
               window.viewer.state.assetUrl === model && window.viewer.state.gaussianCount === count;
      }, [expectedPly, manifest.gaussian_count], {timeout: 180000});
      await waitForLoadingOverlay(viewer);
      const initial = await viewer.evaluate(() => window.viewer.state);
      assert(initial.drawingBuffer.every(dimension => dimension > 10));
      await viewer.evaluate(() => {window.manualCapture = false;});
      await viewer.keyboard.down('w');
      await viewer.waitForFunction(before => {
        const after = window.viewer.state.position;
        return Math.hypot(...after.map((a, i) => a - before[i])) > .004;
      }, initial.position, {timeout: 20000});
      await viewer.keyboard.up('w');
      await viewer.evaluate(() => {window.manualCapture = true;});
      await viewer.screenshot({path: path.join(output, `view_${index}_full_ply.png`), timeout: 120000});
      const moved = await viewer.evaluate(() => window.viewer.state.position);
      await viewer.keyboard.press('v');
      await viewer.waitForFunction(pointUrl => window.viewerReady &&
        window.viewer.state.representation === 'points' && window.viewer.state.assetUrl === pointUrl,
      expectedCloud, {timeout: 120000});
      await waitForLoadingOverlay(viewer);
      await viewer.screenshot({path: path.join(output, `view_${index}_pointcloud.png`), timeout: 120000});
      models.push({name: manifest.name, preferredPly: expectedPly, pointsPly: expectedCloud,
                   gaussians: initial.gaussianCount, renderer: initial.gpuName, initial: initial.position, moved});
      assert.deepEqual(errors, []);
    }
    assert.deepEqual([...external], [], 'The local presentation requested external runtime assets.');
    await fs.writeFile(path.join(output, 'receipt.json'),
      JSON.stringify({packageUrl, viewerUrl: url.href, localLinks, images, videos, fixedCameras,
                      comparedModels, nativeCameras, models, errors}, null, 2) + '\n',
      {flag: 'wx'});
  } finally {
    await browser.close();
  }
}

check().catch(error => {console.error(error); process.exitCode = 1;});
