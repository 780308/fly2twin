'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const [pagePath, output, tools] = process.argv.slice(2);
const {chromium} = require(path.resolve(tools, 'node_modules/playwright-core'));

async function main() {
  const browser = await chromium.launch({
    executablePath: path.resolve(tools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args: ['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--autoplay-policy=no-user-gesture-required']
  });
  try {
    await fs.mkdir(output);
    const page = await browser.newPage({viewport: {width: 1360, height: 900}});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(pathToFileURL(path.resolve(pagePath)).href);
    const imageCount = await page.locator('img').evaluateAll(async list => {
      await Promise.all(list.map(img => img.decode()));
      return list.length;
    });
    const chapters = await page.locator('nav button').allTextContents();
    assert.equal(chapters.length, 5);
    await page.screenshot({path:path.join(output, 'desktop.jpg'),quality:85});
    await page.locator('nav button').nth(2).click();
    const chapter = Number(await page.locator('nav button').nth(2).getAttribute('data-time'));
    await page.waitForFunction(t => document.querySelector('#main').currentTime >= t + .12, chapter);
    const media = [];
    for (const element of await page.locator('video').all()) {
      await element.scrollIntoViewIfNeeded();
      await element.evaluate(async v => {
        v.muted = true;
        await v.play();
      });
      await element.evaluate(v => new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('No decoded video frame within ten seconds')), 10000);
        v.requestVideoFrameCallback(() => { clearTimeout(timer); resolve(); });
      }));
      media.push(await element.evaluate(v => {
        v.pause();
        return {file:v.currentSrc.split('/').pop(), width:v.videoWidth, height:v.videoHeight,
                duration:v.duration, time:v.currentTime, decodedFrames:v.getVideoPlaybackQuality().totalVideoFrames};
      }));
    }
    assert.equal(media.length, 2);
    assert.ok(media.every(v => v.decodedFrames > 0 && v.duration >= 45 && v.duration <= 90));
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(output,'playback.json'),JSON.stringify({chapters, media, imageCount, errors},null,2)+'\n');
  } finally {
    await browser.close();
  }
}
main().catch(e => { console.error(e); process.exitCode=1; });
