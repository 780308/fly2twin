'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const [runArg, browserArg] = process.argv.slice(2);
const run = path.resolve(runArg);
const browserTools = path.resolve(browserArg);
const {chromium} = require(path.join(browserTools,'node_modules/playwright-core'));

async function verify() {
  const browser = await chromium.launch({
    executablePath: path.join(browserTools,'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args:['--no-sandbox','--disable-dev-shm-usage'],
  });
  const errors = [];
  const network = [];
  const imageCount = {bridge:0, holdout:0};
  try {
    const page = await browser.newPage({viewport:{width:1280,height:980}});
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (!request.url().startsWith('file://')) network.push(request.url());
    });
    await page.goto(pathToFileURL(path.join(run,'index.html')).href);
    const reloaded = [];
    for(let i=941;i<=962;i++){
      await page.locator('#frameBridge').evaluate((el, value) => {
        el.value=value; el.dispatchEvent(new Event('input',{bubbles:true}));
      }, i);
      assert.equal(await page.locator('#bridgeId').textContent(),String(i));
      imageCount.bridge += await page.locator('#bridgeImages img').evaluateAll(
        async images => {await Promise.all(images.map(image => image.decode())); return images.length;});
      reloaded.push(i);
    }
    await page.locator('#previous').click();
    assert.equal(await page.locator('#bridgeId').textContent(),'961');
    await page.locator('#next').click();
    assert.equal(await page.locator('#bridgeId').textContent(),'962');
    const frameIds = await page.locator('#frames option').evaluateAll(o=>o.map(x=>Number(x.value)));
    assert.deepEqual(frameIds,[925,929,945,949,953,957,1060,1064,1068,1072,1076,1080]);
    const methods = await page.locator('#methods option').evaluateAll(o=>o.map(x=>x.value));
    for(const choice of frameIds){
      await page.selectOption('#frames',String(choice));
      for(const method of methods){
        await page.selectOption('#methods',method);
        assert.equal(await page.locator('#surfaceTable tbody tr').count(),3);
      }
      await page.selectOption('#methods','segmented_sim3');
      imageCount.holdout += await page.locator('#holdImages img').evaluateAll(
        async images => {await Promise.all(images.map(image => image.decode())); return images.length;});
    }
    await page.selectOption('#frames','1060');
    assert.equal(await page.locator('#holdImages img').count(),0);
    assert.match(await page.locator('#holdNote').textContent(),/仅核对元数据/);
    await page.selectOption('#frames','953');
    await page.selectOption('#methods','historical_map_segmented');
    await page.locator('#holdImages img').evaluateAll(images=>Promise.all(images.map(i=>i.decode())));
    await page.locator('#holdout').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(run,'holdout_0953_browser.png')});
    const video = await page.locator('video').evaluate(async el => {
      el.muted=true;
      await el.play();
      await new Promise(resolve=>el.requestVideoFrameCallback(resolve));
      el.pause();
      return {width:el.videoWidth,height:el.videoHeight,duration_s:el.duration};
    });
    assert.ok(video.duration_s>30 && video.width===1280 && video.height===720);
    const links = await page.locator('.exports a').evaluateAll(a=>a.map(el=>el.getAttribute('href')));
    await Promise.all(links.map(link=>fs.access(path.join(run,link))));
    assert.deepEqual(errors,[]);
    assert.deepEqual(network,[]);
    const receipt={run:path.basename(run),local_file:true,raw_bridge_indices:reloaded, frozen_holdout_frames:frameIds,
                   methods, image_decodes:imageCount, guard_1060_pixels_loaded:0, exported_artifact_links:links.length,
                   video, page_errors:errors, external_requests:network};
    await fs.writeFile(path.join(run,'browser_readback.json'),JSON.stringify(receipt,null,2)+'\n');
  } finally {
    await browser.close();
  }
}
verify().catch(error=>{console.error(error);process.exitCode=1;});
