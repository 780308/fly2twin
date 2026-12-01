const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const path = require('node:path');
const { createInterface } = require('node:readline');

const [root, python, resultFolder = 'browser'] = process.argv.slice(2);
const work = path.dirname(path.dirname(root));
const tools = path.join(work, 'progress/.browser');
const { chromium } = require(path.join(tools, 'node_modules/playwright-core'));
const binary = path.join(tools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell');
const output = path.join(root, resultFolder);

async function main() {
  fs.mkdirSync(output);
  const server = spawn(python, ['-B', '-m', 'scripts.reproduction.round2_serve', '--port', '0', '--root',
    path.join(root, 'showcase')], { stdio: ['ignore', 'pipe', 'inherit'] });
  let browser;
  const report = { passed: false, pageErrors: [], httpErrors: [] };
  try {
    const lines = createInterface({ input: server.stdout });
    const start = await Promise.race([
      once(lines, 'line').then(([first]) => first),
      once(server, 'exit').then(code => { throw Error(`HTTP server exited ${code}`); }),
    ]);
    report.url = start;
    browser = await chromium.launch({ executablePath: binary, headless: true, args: ['--no-sandbox',
      '--disable-dev-shm-usage', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
    const page = await browser.newPage({ viewport: { width: 1100, height: 740 } });
    page.setDefaultTimeout(90000);
    page.on('pageerror', err => report.pageErrors.push(err.message));
    page.on('response', response => {
      if (response.status() >= 400 && new URL(response.url()).pathname !== '/favicon.ico') {
        report.httpErrors.push(`${response.status()} ${response.url()}`);
      }
    });
    await page.goto(start);
    assert.equal(await page.locator('h1').textContent(), 'Windsor silo');
    const video = page.locator('video');
    await video.scrollIntoViewIfNeeded();
    await page.waitForFunction(() => document.querySelector('video').readyState >= 1);
    await video.evaluate(element => { element.currentTime = 10; });
    await page.waitForFunction(() => {
      const element = document.querySelector('video');
      return element.currentTime >= 10 && element.readyState >= 2 && !element.seeking;
    });
    report.video = await video.evaluate(element => ({ seconds: element.duration, width: element.videoWidth,
      height: element.videoHeight, seekedToSecond: element.currentTime }));
    assert.equal(report.video.seconds, 30);
    assert.equal(report.video.width, 640);
    await video.screenshot({ path: path.join(output, 'video.png') });
    const scene = JSON.parse(fs.readFileSync(path.join(root, 'asset/export/scene-web.json')));
    const tier = JSON.parse(fs.readFileSync(path.join(root, 'asset/export/web-assets.json'))).high;
    const viewer = new URL(await page.locator('.viewer').getAttribute('href'), start);
    viewer.searchParams.set('allowSoftware', '1');
    viewer.searchParams.set('benchmark', '1');
    viewer.searchParams.set('resolution', '.5');
    const response = page.waitForResponse(res => res.ok() && new URL(res.url()).pathname.endsWith('/high.spz'));
    await page.goto(viewer.href);
    const received = await (await response).body();
    const checksum = createHash('sha256').update(received).digest('hex');
    assert.equal(checksum, tier.sha256);
    assert.equal(received.length, tier.bytes);
    await page.waitForFunction(() => window.viewerReady === true
      && Number(getComputedStyle(document.getElementById('loading')).opacity) < .01);
    await page.evaluate(() => { window.manualCapture = true; window.viewer.referenceView(); });
    report.device = await page.evaluate(() => window.viewerDevice);
    const initial = await page.evaluate(() => window.viewer.state);
    assert.equal(initial.gaussianCount, scene.gaussian_count);
    assert.equal(initial.representation, 'splat');
    await page.screenshot({ path: path.join(output, 'gaussians.png') });
    await page.keyboard.down('w');
    try {
      await page.evaluate(() => window.viewer.step(.3));
    } finally {
      await page.keyboard.up('w');
    }
    const moved = await page.evaluate(() => window.viewer.state.position);
    assert.notDeepEqual(moved, initial.position);
    const pointResponse = page.waitForResponse(res => res.ok() && new URL(res.url()).pathname.endsWith('/cloud.ply'));
    await page.keyboard.press('v');
    await pointResponse;
    await page.waitForFunction(() => window.viewerReady && window.viewer.state.representation === 'points');
    const pointCount = await page.evaluate(() => window.viewer.state.points);
    assert.ok(pointCount > 0);
    await page.screenshot({ path: path.join(output, 'points.png') });
    assert.deepEqual(report.pageErrors, []);
    assert.deepEqual(report.httpErrors, []);
    Object.assign(report, { gaussians: initial.gaussianCount, points: pointCount, fullWebModelSha256: checksum,
      browserModelBytes: received.length, initialCameraPosition: initial.position, movedCameraPosition: moved, passed: true });
  } finally {
    fs.writeFileSync(path.join(output, 'report.json'), JSON.stringify(report, null, 2) + '\n');
    if (browser) await browser.close();
    server.kill();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
