'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const repo = path.resolve(__dirname, '../..');
const workspace = path.resolve(process.env.FLY2TWIN_WORK || path.join(repo, '..', 'fly2twin_work'));
const progress = path.join(workspace, 'progress');
const tool = name => require(path.join(progress, '.browser', 'node_modules', name));
const url = process.env.FLY2TWIN_REVIEW_URL || 'http://127.0.0.1:8765/fly2twin_work/progress/index.html';
const out = path.join(progress, 'browser-check');
const run = process.env.FLY2TWIN_RUN || '20261128_v1';

async function imageReady(page, selector) {
  await page.waitForFunction(sel => {
    const img = document.querySelector(sel);
    return img?.complete && img.naturalWidth > 0;
  }, selector, {timeout: 10000});
}

async function hashCanvas(page, selector) {
  return page.locator(selector).evaluate(canvas => {
    const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let hash = 0;
    for (let pos = 0; pos < pixels.length; pos += 12) hash = ((hash * 33) ^ pixels[pos]) | 0;
    return hash;
  });
}

async function expectDifferentCanvas(page, selector, expected) {
  for (let count = 0; count < 20; count++) {
    if (await hashCanvas(page, selector) !== expected) return;
    await page.waitForTimeout(100);
  }
  throw Error('Canvas has not changed: ' + selector);
}

function observe(page, errors) {
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text());
  });
  page.on('response', response => {
    if (response.status() >= 400 && !response.url().endsWith('favicon.ico')) {
      errors.push(response.status() + ' ' + response.url());
    }
  });
}

async function reviewHome(browser, report) {
  const page = await browser.newPage({viewport:{width:1440,height:1050}});
  observe(page, report.errors);
  const response = await page.goto(url);
  assert.equal(response.status(), 200);
  await page.getByRole('heading', {name:'场景重建进度'}).waitFor();
  for (const selector of ['.scene-card:nth-child(1) img', '.scene-card:nth-child(2) img']) await imageReady(page, selector);
  await page.screenshot({path:path.join(out,'home.png'),fullPage:true});
  report.combinedVideo = await reviewMedia(page, 'combined', 60, 90);
  const routes = await page.locator('.scene-card').evaluateAll(cards => cards.map(card => card.href));
  assert.equal(routes.length, 2);
  await page.getByRole('link', {name:/Counter/}).click();
  await page.getByRole('heading', {name:'Counter',exact:true}).waitFor();
  await page.close();
  return routes;
}

async function reviewMedia(page, scene, minimum = 30, maximum = 45) {
  if (!await page.locator('video').count()) return {status:'not-yet-published'};
  const result = await page.locator('video').evaluate(async video => {
    video.muted = true;
    const playable = Boolean(video.canPlayType('video/mp4; codecs="avc1.42001E"'));
    const outcome = await Promise.race([
      video.play().then(() => 'playing', error => error.message),
      new Promise(resolve => setTimeout(() => resolve('timeout'), 6500)),
    ]);
    if (outcome === 'playing') {
      await new Promise(resolve => setTimeout(resolve, 500));
      video.pause();
    }
    return {playable, outcome, duration:Number.isFinite(video.duration) ? video.duration : null,
      currentTime:video.currentTime, readyState:video.readyState, mediaError:video.error?.message};
  });
  if (result.outcome === 'playing') {
    assert(result.duration >= minimum && result.duration <= maximum);
    assert(result.currentTime > 0);
    await page.locator('video').screenshot({path:path.join(out, scene + '-video.png')});
  }
  else throw Error(scene + ' playback: ' + JSON.stringify(result));
  return result;
}

async function reviewScene(browser, address, index, report) {
  const key = ['counter', 's20'][index];
  const entry = {key, address, errors:[]};
  report.scenes.push(entry);
  const page = await browser.newPage({viewport:{width:1440,height:980}});
  observe(page, entry.errors);
  await page.goto(address);
  await page.locator('#split').selectOption('train');
  await imageReady(page, '#source-rgb img');
  await page.locator('#frame option').first().waitFor({state:'attached'});
  const first = await page.locator('#frame').inputValue();
  await page.getByRole('button', {name:'下一帧'}).click();
  const second = await page.locator('#frame').inputValue();
  assert.notEqual(first, second);
  await imageReady(page, '#source-depth img');
  entry.sampleDepth = second;
  await page.locator('#photos').screenshot({path:path.join(out,key+'-photos.png')});
  await page.locator('#point-off').scrollIntoViewIfNeeded();
  await page.waitForFunction(() => document.querySelector('#point-off')?.width > 300);
  const start = await hashCanvas(page, '#point-off');
  const rightStart = await hashCanvas(page, '#point-on');
  const box = await page.locator('#point-off').boundingBox();
  await page.mouse.move(box.x + 160, box.y + 120);
  await page.mouse.down();
  await page.mouse.move(box.x + 226, box.y + 145, {steps:4});
  await page.mouse.up();
  await expectDifferentCanvas(page, '#point-off', start);
  await expectDifferentCanvas(page, '#point-on', rightStart);
  await page.locator('#camera-view').click();
  await page.waitForFunction(() => document.querySelector('#point-caption')?.textContent.includes('已应用'));
  await page.locator('#point-off').locator('..').locator('..').screenshot({path:path.join(out,key+'-geometry.png')});
  await page.locator('#point-play').click();
  await page.waitForFunction(() => Number(document.querySelector('#growth').value) < 90);
  await page.locator('#window-play').click();
  await page.waitForFunction(() => Number(document.querySelector('#window-density').value) === 0);
  const early = await hashCanvas(page, '#window-cloud');
  await expectDifferentCanvas(page, '#window-cloud', early);
  await page.locator('#worst-frame').click();
  await imageReady(page, '#eval-pair img');
  entry.worstView = await page.locator('#eval-frame').inputValue();
  entry.worstScore = await page.locator('#eval-score').textContent();
  await page.locator('#inspect-eval-frame').click();
  assert.equal(await page.locator('#frame').inputValue(), entry.worstView);
  await page.locator('#evaluation').screenshot({path:path.join(out,key+'-evaluation.png')});
  entry.video = await reviewMedia(page, key);
  const viewer = await page.getByRole('link', {name:'原生查看器 ↗'}).getAttribute('href');
  assert.equal(entry.errors.length, 0, entry.errors.join('\n'));
  await page.close();
  return new URL(viewer,address).href;
}

async function nativeViewer(browser, address, index, report) {
  const key = ['counter','s20'][index];
  const entry = {key,address,errors:[]};
  report.native.push(entry);
  const page = await browser.newPage({viewport:{width:480,height:320},deviceScaleFactor:1});
  observe(page, entry.errors);
  await page.goto(address + '&allowSoftware=1&capture=1&noBackdrop=1&benchmark=1&resolution=0.7');
  await page.waitForFunction(() => window.viewerReady === true || window.viewerBlocked ||
    document.querySelector('#error:not([hidden])')?.textContent, null, {timeout:110000});
  const before = await page.evaluate(() => ({state:window.viewer?.state,device:window.viewerDevice,
    block:window.viewerBlocked,error:document.querySelector('#error:not([hidden])')?.textContent}));
  entry.gaussians = before;
  assert(before.state?.ready, JSON.stringify(before));
  assert(before.device.software, 'Native verification must use the software renderer');
  assert.equal(before.state.quality, 'high');
  assert.equal(before.state.guard, true);
  assert(before.state.assetUrl.endsWith('/gaussians.ply'));
  assert(before.state.gaussianCount > 100000);
  entry.gaussianFramebuffer = await nativeFrame(page, key + '-native-gaussians.png');
  const initialPosition = await page.evaluate(() => window.viewer.state.position);
  await page.keyboard.down('w');
  await page.waitForTimeout(1050);
  await page.keyboard.up('w');
  const movedPosition = await page.evaluate(() => window.viewer.state.position);
  entry.movement = Math.hypot(...movedPosition.map((value,i) => value - initialPosition[i]));
  entry.wasdMovementObserved = entry.movement > 1e-6;
  await page.keyboard.press('v');
  await page.waitForFunction(() => window.viewer?.state.ready && window.viewer.state.representation === 'points',
    null,{timeout:110000});
  entry.points = await page.evaluate(() => window.viewer.state);
  assert(entry.points.assetUrl.endsWith('/cloud.ply'));
  entry.pointFramebuffer = await nativeFrame(page, key + '-native-points.png');
  assert.equal(entry.errors.length, 0, entry.errors.join('\n'));
  await page.close();
}

async function nativeFrame(page, file) {
  const encoded = await page.locator('#viewport canvas').evaluate(canvas => canvas.toDataURL('image/png'));
  const bytes = Buffer.from(encoded.split(',')[1], 'base64');
  const {PNG} = tool('pngjs');
  const frame = PNG.sync.read(bytes);
  let visible = 0;
  const rgb = new Set();
  for (let n = 0; n < frame.data.length; n += 4) {
    if (frame.data[n + 3] > 0) {
      visible++;
      if (rgb.size <= 300) rgb.add((frame.data[n] << 16) + (frame.data[n+1] << 8) + frame.data[n+2]);
    }
  }
  const evidence = {visible, rgb:rgb.size, width:frame.width, height:frame.height};
  assert(evidence.visible > 100 && evidence.rgb > 20, JSON.stringify(evidence));
  fs.writeFileSync(path.join(out,file), bytes);
  return evidence;
}

async function offlineReview(browser, report) {
  const page = await browser.newPage();
  observe(page, report.errors);
  await page.goto(pathToFileURL(path.join(progress, 'index.html')).href);
  await page.getByRole('link', {name:/Counter/}).click();
  await imageReady(page, '#source-rgb img');
  await page.waitForFunction(() => document.querySelector('#point-off')?.width > 300);
  report.offline = {scene:await page.locator('h1').textContent(),origin:new URL(page.url()).protocol};
  await page.close();
}

async function main() {
  fs.mkdirSync(out,{recursive:true});
  const pkg = tool('@sparticuz/chromium');
  const browser = await tool('playwright-core').chromium.launch({
    executablePath: process.env.FLY2TWIN_CHECK_CHROME || await pkg.executablePath(),
    headless: true,
    args: ['--no-sandbox','--disable-dev-shm-usage','--disable-gpu-compositing','--use-gl=angle','--use-angle=swiftshader',
      '--enable-unsafe-swiftshader','--disable-gpu-sandbox','--disable-background-networking'],
  });
  const report = {run,address:url,browser:browser.version(),errors:[],scenes:[],native:[]};
  try {
    const routes = await reviewHome(browser,report);
    const nativeAddresses = [];
    for (const [index, route] of routes.entries()) {
      nativeAddresses.push(await reviewScene(browser,route,index,report));
    }
    await offlineReview(browser,report);
    report.reviewPass = true;
    if (!process.argv.includes('--skip-native')) {
      for (const [index, address] of nativeAddresses.entries()) await nativeViewer(browser,address,index,report);
    }
    assert.equal(report.errors.length, 0, report.errors.join('\n'));
    report.pass = true;
  } catch (error) {
    report.failure = error.stack;
    report.pass = false;
    throw error;
  } finally {
    await browser.close();
    fs.writeFileSync(path.join(out,'check.json'),JSON.stringify(report,null,2)+'\n');
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
