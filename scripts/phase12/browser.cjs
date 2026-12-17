// Run in a fresh Chrome profile against the extracted directory or the deployed URL.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const [browserDir, target, out] = process.argv.slice(2);
if (!out) throw Error('Usage: node browser.cjs <browser tools> <offline directory or https URL> <evidence dir>');
const tools = path.resolve(browserDir);
const {chromium} = require(path.join(tools, 'node_modules/playwright-core'));
const remote = /^https:\/\//.test(target);
const url = remote ? target : pathToFileURL(path.resolve(target, 'index.html')).href;

async function check(browser, width) {
  const page = await browser.newPage({viewport: {width, height: width === 390 ? 844 : 980},
    isMobile: width === 390, hasTouch: width === 390, locale: 'zh-CN'});
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('response', response => {
    if (response.status() >= 400) errors.push(response.url() + ' ' + response.status());
  });
  if (!remote) await page.context().setOffline(true);
  const resp = await page.goto(url, {timeout: 60000, waitUntil: 'domcontentloaded'});
  if (remote) assert.equal(resp.status(), 200);
  const cfg = await page.evaluate(() => window.FLY2TWIN);
  assert.equal(cfg.offline, !remote);
  assert.equal(await page.locator('#assets').isVisible(), !remote);
  assert.equal(await page.locator('#stages figure').count(), 4);
  assert.equal(await page.locator('#native-metrics tbody tr').count(), cfg.comparison.variant === 'C0' ? 2 : 4);
  await page.waitForFunction(() => [...document.querySelectorAll('#stages img, #fixed img, #compare-board img')]
    .every(image => image.complete && image.naturalWidth > 0), null, {timeout: 60000});
  const output = {width, run: cfg.run, recommended: cfg.recommended, clips: [], gallery: []};
  const buttons = await page.locator('#clips button').all();
  assert.equal(buttons.length, cfg.clips.length);
  for (const [i, button] of buttons.entries()) {
    const clip = cfg.clips[i];
    await button.click();
    await page.waitForFunction(() => {
      const v = document.querySelector('video');
      return v.currentSrc === document.querySelector('#film-file').href &&
        v.currentTime > .18 && !v.paused && v.videoWidth === 1920 && v.videoHeight === 1080;
    }, null, {timeout: 60000});
    const video = page.locator('video');
    const data = await video.evaluate(v => ({
      width: v.videoWidth, height: v.videoHeight, duration: v.duration, played: +v.currentTime.toFixed(3),
      file: v.currentSrc.split('/').pop(), decoded: v.getVideoPlaybackQuality().totalVideoFrames,
    }));
    assert.ok(Math.abs(data.duration - clip.duration_s) < .051 && data.decoded > 0);
    assert.equal(data.file, path.basename(clip.file));
    await video.evaluate(v => {v.pause(); v.currentTime = v.duration * .56;});
    await page.waitForFunction(() => {
      const v = document.querySelector('video');
      return !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime/v.duration-.56) < .01;
    }, null, {timeout: 60000});
    if (i === 0) {
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({path: path.join(out, width+'-main.png')});
    }
    await video.evaluate(v => {v.currentTime = v.duration - .4; return v.play();});
    await page.waitForFunction(() => document.querySelector('video').ended, null, {timeout: 60000});
    output.clips.push({arm: clip.arm, ...data, midpoint_seek: true, ended_after_seek: true});
  }
  for (const button of await page.locator('#gallery button').all()) {
    await button.click();
    await page.waitForFunction(() => {
      const img = document.querySelector('#compare-board img');
      return img.complete && img.naturalWidth > 0;
    }, null, {timeout: 60000});
    output.gallery.push(await button.innerText());
  }
  await page.locator('#stages button').nth(2).click();
  await page.waitForFunction(() => document.querySelector('#full-image').naturalWidth === 640);
  assert.equal(await page.locator('dialog').isVisible(), true);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('dialog').isVisible(), false);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  assert.deepEqual(errors, []);
  await page.close();
  return {...output, zoom: true, horizontal_overflow: false, errors};
}

(async () => {
  await fs.mkdir(out, {recursive:true});
  const browser = await chromium.launch({
    executablePath: path.join(tools,'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args: ['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage'],
  });
  try {
    const results = [];
    for (const width of [390, 1440]) results.push(await check(browser, width));
    const receipt = {utc: new Date().toISOString(), status: 'PASS', browser: browser.version(),
      url: remote ? url : 'file:///.../index.html', network_disabled: !remote, results};
    await fs.writeFile(path.join(out,'playback.json'), JSON.stringify(receipt, null, 2)+'\n');
    console.log(JSON.stringify(receipt));
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode=1;});
