const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const {createInterface} = require('node:readline');
const {once} = require('node:events');

const [run, python] = process.argv.slice(2);
const work = path.dirname(path.dirname(run));
const tools = path.join(work, 'progress/.browser');
const {chromium} = require(path.join(tools, 'node_modules/playwright-core'));
const executablePath = path.join(tools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell');
const output = path.join(run, 'browser');

async function main() {
  fs.mkdirSync(output);
  const server = spawn(python, [path.join(__dirname, 'serve.py'), run, '--port', '0'],
                       {stdio: ['ignore', 'pipe', 'inherit']});
  let browser;
  const report = {errors: [], passed: false};
  try {
    const lines = createInterface({input: server.stdout});
    const base = await Promise.race([
      once(lines, 'line').then(([line]) => line),
      once(server, 'exit').then(code => { throw new Error('HTTP server exited: ' + code); }),
    ]);
    report.url = base;
    browser = await chromium.launch({executablePath, headless: true, args: ['--no-sandbox',
      '--disable-dev-shm-usage', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
    const page = await browser.newPage({viewport: {width: 960, height: 620}});
    page.setDefaultTimeout(45000);
    page.on('pageerror', error => report.errors.push(error.message));
    page.on('response', response => {
      if (response.status() >= 400) report.errors.push(`${response.status()} ${response.url()}`);
    });
    await page.goto(base);
    await page.locator('.frames img').first().waitFor();
    const video = page.locator('video');
    await video.scrollIntoViewIfNeeded();
    await page.waitForFunction(() => {
      const v = document.querySelector('video');
      return Number.isFinite(v.duration) && v.readyState >= 2;
    });
    await video.evaluate(v => {v.currentTime = 3;});
    await page.waitForFunction(() => {
      const v = document.querySelector('video');
      return v.currentTime >= 3 && v.readyState >= 2;
    });
    report.video = await video.evaluate(v => ({seconds: v.duration, sample_second: v.currentTime,
                                                width: v.videoWidth, height: v.videoHeight}));
    assert.equal(report.video.seconds, 8);
    await video.screenshot({path: path.join(output, 'video.png')});
    const scene = JSON.parse(fs.readFileSync(path.join(run, 'export/scene.json')));
    const fullModel = page.waitForResponse(response => response.url() === base + 'export/gaussians.ply' && response.ok());
    const viewerUrl = new URL(await page.locator('.action').getAttribute('href'), base);
    viewerUrl.searchParams.set('benchmark', '1');
    viewerUrl.searchParams.set('resolution', '.5');
    await page.goto(viewerUrl.href);
    await fullModel;
    await page.waitForFunction(() => window.viewerReady === true
      && Number(getComputedStyle(document.getElementById('loading')).opacity) < .01);
    report.device = await page.evaluate(() => window.viewerDevice);
    await page.evaluate(() => {window.manualCapture = true; window.viewer.referenceView();});
    report.gaussians = await page.evaluate(() => window.viewer.state);
    assert.equal(report.gaussians.gaussianCount, scene.gaussian_count);
    assert.equal(report.gaussians.representation, 'splat');
    await page.screenshot({path: path.join(output, 'gaussians.png')});
    await page.keyboard.down('w');
    try {
      await page.evaluate(() => window.viewer.step(.3));
    } finally {
      await page.keyboard.up('w');
    }
    report.moved = await page.evaluate(() => window.viewer.state);
    assert.notDeepEqual(report.moved.position, report.gaussians.position);
    const cloud = page.waitForResponse(response => response.url() === base + 'export/cloud.ply' && response.ok());
    await page.keyboard.press('v');
    await cloud;
    await page.waitForFunction(() => window.viewerReady && window.viewer.state.representation === 'points');
    report.points = await page.evaluate(() => window.viewer.state);
    assert.ok(report.points.points);
    await page.screenshot({path: path.join(output, 'points.png')});
    assert.deepEqual(report.errors, []);
    report.passed = true;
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
