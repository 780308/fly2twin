// Exercise the optional local viewer with CPU WebGL. This is not a GPU benchmark.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const [browserDir, dir, output, port = '8090'] = process.argv.slice(2);
if (!output) throw new Error('Usage: node inspector.cjs <browser tools> <offline dir> <evidence dir> [port]');
const tools = path.resolve(browserDir), root = path.resolve(dir);
const {chromium} = require(path.join(tools, 'node_modules/playwright-core'));
const base = 'http://127.0.0.1:' + port + '/';
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'model/export/scene.json')));
const head = Buffer.alloc(256);
const fd = fs.openSync(path.join(root,'model/export/cloud.ply'));
fs.readSync(fd, head);
fs.closeSync(fd);
const vertices = Number(head.toString('ascii').match(/element vertex (\d+)/)[1]);
assert.equal(vertices, 60000);
assert.equal(manifest.preferred_model.sh_degree, 3);

async function test() {
  fs.mkdirSync(output, {recursive: true});
  const errors = [], hits = new Set();
  const server = spawn('python3', ['-m','http.server',port,'--bind','127.0.0.1'], {
    cwd: root, env: {...process.env, PYTHONUNBUFFERED:'1'}, stdio: ['ignore','pipe','ignore']});
  let browser;
  try {
    await new Promise((resolve, reject) => {
      server.once('exit', () => reject(new Error('Local web server did not start')));
      server.once('error', reject);
      server.stdout.once('data', resolve);
    });
    browser = await chromium.launch({
      executablePath: path.join(tools,'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
      args:['--no-sandbox','--disable-dev-shm-usage','--use-angle=swiftshader','--use-gl=angle','--enable-unsafe-swiftshader']});
    const page = await browser.newPage({viewport:{width:640,height:480}});
    page.setDefaultTimeout(240000);
    page.on('pageerror', e => errors.push(String(e)));
    page.on('console', m => {if (m.type() === 'error') errors.push(m.text());});
    page.on('request', r => {
      if (/^https?:/.test(r.url())) assert.ok(r.url().startsWith(base));
    });
    page.on('response', r => {
      if (r.status() >= 400) errors.push(r.url()+' '+r.status());
      if (r.url().startsWith(base)) hits.add(new URL(r.url()).pathname);
    });
    const target = 'viewer/index.html?manifest=../model/export/scene.json&quality=high&allowSoftware=1&benchmark=1';
    if (fs.existsSync(path.join(root,'index.html'))) {
      await page.goto(base);
      assert.equal(await page.locator('#inspect').getAttribute('href'), target);
      await page.locator('#inspect').click();
    } else {
      await page.goto(base + target);
    }
    await page.waitForFunction(() => window.viewerReady || document.querySelector('#error')?.hidden === false);
    if (!await page.evaluate(() => window.viewerReady)) throw new Error('Viewer failed');
    await page.evaluate(() => window.viewer.referenceView());
    await page.keyboard.press('h');
    const views = [];
    for (const type of ['splat','points','splat']) {
      if (views.length) await page.keyboard.press('v');
      await page.waitForFunction(t => window.viewerReady && window.viewer.state.representation === t &&
        window.viewer.state.ready && window.viewer.state.idleSettled, type);
      await page.waitForFunction(() => {
        const overlay = document.querySelector('#loading');
        return overlay.classList.contains('done') && Number(getComputedStyle(overlay).opacity) === 0;
      });
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const state = await page.evaluate(() => window.viewer.state);
      assert.equal(state.quality,'high');
      assert.equal(state.droneVisible, false);
      if (type === 'splat') assert.equal(state.gaussianCount, manifest.gaussian_count);
      const file = type === 'splat' ? 'gaussians.ply' : 'cloud.ply';
      assert.equal(state.assetUrl, base+'model/export/'+file);
      const pose = [...state.camera, ...state.cameraQuaternion];
      if (views.length) assert.ok(pose.every((x,i) => Math.abs(x - views[0].pose[i]) < 1e-6));
      const shot = views.length+'-'+type+'.png';
      const png = await page.screenshot({path:path.join(output,shot)});
      assert.ok(png.length > 16000);
      views.push({representation:type, file, shot, pose, bytes:png.length});
      console.log(type, file, png.length);
    }
    assert.ok(hits.has('/model/export/gaussians.ply') && hits.has('/model/export/cloud.ply'));
    assert.ok(views[1].bytes !== views[0].bytes);
    assert.deepEqual(errors, []);
    const result = {utc:new Date().toISOString(),status:'PASS',browser:browser.version(),
      device:await page.evaluate(() => window.viewerDevice), gaussians:manifest.gaussian_count,
      points:vertices, same_pose:true, loading_overlay_hidden:true, views, requests:[...hits].sort(), errors};
    fs.writeFileSync(path.join(output,'inspector.json'),JSON.stringify(result,null,2)+'\n');
  } catch (e) {
    console.error(e, errors.slice(0,4), Array.from(hits).slice(-7));
    process.exitCode = 1;
  } finally {
    server.kill();
    if (browser) await browser.close();
  }
}
test();
