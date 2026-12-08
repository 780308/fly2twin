'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const [browserHome, output, site='https://780308.github.io/fly2twin/showcase/windsor/'] = process.argv.slice(2);
const {chromium} = require(path.resolve(browserHome, 'node_modules/playwright-core'));
const manifest = require('./asset_manifest.json').assets;
const base = new URL(site);
const report = {site, anonymous:true, started:new Date().toISOString(), errors:[]};
const digest = buffer => crypto.createHash('sha256').update(buffer).digest('hex');

async function main() {
  await fs.mkdir(output,{recursive:true});
  const proxy = process.env.HTTPS_PROXY ? new URL(process.env.HTTPS_PROXY) : null;
  const browser = await chromium.launch({executablePath:path.resolve(browserHome,'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    headless:true, args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'],
    proxy:proxy?{server:proxy.origin, bypass:'127.0.0.1,localhost'}:undefined});
  try {
    const context = await browser.newContext({viewport:{width:1080,height:740}});
    assert.equal((await context.cookies()).length,0);
    const page = await context.newPage();
    page.setDefaultTimeout(120000);
    page.on('pageerror',err=>report.errors.push(err.message));
    page.on('response',res=>{if(res.status()>=400 && !res.url().endsWith('/favicon.ico'))report.errors.push(res.status()+' '+res.url());});
    const home = await page.goto(site,{waitUntil:'domcontentloaded'});
    assert.equal(home.status(),200);
    assert.equal(await page.locator('h1').textContent(),'Windsor 筒仓');
    assert.equal(await page.locator('#download-list a').count(),8);
    await page.locator('.hero img').evaluate(img=>img.decode());
    await page.screenshot({path:path.join(output,'overview.jpg'),quality:85});
    const modelUrl=new URL(await page.locator('#open-model').getAttribute('href'),base);
    const meshUrl=new URL(await page.locator('#open-mesh').getAttribute('href'),base);
    const video=page.locator('video');
    await video.scrollIntoViewIfNeeded();
    await page.waitForFunction(()=>document.querySelector('video').readyState>=1);
    await video.evaluate(v=>{v.currentTime=20;});
    await page.waitForFunction(()=>{const v=document.querySelector('video');return !v.seeking&&v.currentTime>=19.9&&v.readyState>=2;});
    report.video=await video.evaluate(v=>({duration:v.duration,width:v.videoWidth,height:v.videoHeight,seek:v.currentTime}));
    assert.equal(report.video.duration,30); assert.equal(report.video.width,640);
    modelUrl.searchParams.set('benchmark','1');modelUrl.searchParams.set('resolution','.5');
    const high=page.waitForResponse(res=>res.ok()&&new URL(res.url()).pathname.endsWith('/high.spz'));
    await page.goto(modelUrl.href,{waitUntil:'domcontentloaded'});
    const highBytes=await (await high).body();
    assert.equal(digest(highBytes),manifest['high.spz'].sha256);
    await page.waitForFunction(()=>window.viewerReady&&Number(getComputedStyle(document.querySelector('#loading')).opacity)<.01);
    await page.evaluate(()=>{window.manualCapture=true;window.viewer.referenceView();});
    const before=await page.evaluate(()=>window.viewer.state);
    assert.equal(before.gaussianCount,669540);
    await page.screenshot({path:path.join(output,'gaussian.jpg'),quality:85});
    await page.keyboard.down('w');await page.evaluate(()=>window.viewer.step(.3));await page.keyboard.up('w');
    const moved=await page.evaluate(()=>window.viewer.state.position);
    assert.notDeepEqual(moved,before.position);
    const cloud=page.waitForResponse(res=>res.ok()&&new URL(res.url()).pathname.endsWith('/cloud.ply'));
    await page.keyboard.press('v');
    const cloudBytes=await (await cloud).body();
    assert.equal(digest(cloudBytes),manifest['cloud.ply'].sha256);
    await page.waitForFunction(()=>window.viewerReady&&window.viewer.state.representation==='points');
    report.interaction={gaussians:before.gaussianCount, renderer:await page.evaluate(()=>window.viewerDevice.renderer),initial:before.position,moved,
      highSha256:digest(highBytes), cloudSha256:digest(cloudBytes),pointLayer:await page.evaluate(()=>window.viewer.state.representation)};
    await page.screenshot({path:path.join(output,'cloud.jpg'),quality:85});
    await page.goto(meshUrl.href);
    await page.waitForFunction(()=>window.truckSurface?.triangles);
    await page.locator('#wire').click();
    assert.equal(await page.locator('#wire').getAttribute('aria-pressed'),'true');
    const canvas=page.locator('canvas');
    const box=await canvas.boundingBox();
    for(const [x,y] of [[.5,.5],[.5,.7],[.35,.6],[.75,.65],[.5,.8]]){
      await canvas.click({position:{x:box.width*x,y:box.height*y}});
      if(await page.evaluate(()=>window.truckSurface.lastHit))break;
    }
    report.mesh=await page.evaluate(()=>window.truckSurface);
    assert.equal(report.mesh.triangles,116346);assert.ok(report.mesh.lastHit);
    await page.screenshot({path:path.join(output,'surface.jpg'),quality:85});
    const weekly=await page.goto(new URL('../../weekly/2026-11-29/',base).href,{waitUntil:'domcontentloaded'});
    assert.equal(weekly.status(),200); report.weeklyStatus=weekly.status();
    assert.deepEqual(report.errors,[]);
    report.passed=true;
  } finally {
    report.finished=new Date().toISOString();await fs.writeFile(path.join(output,'report.json'),JSON.stringify(report,null,2)+'\n');await browser.close();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1});
