/* Check the local review page, real MP4 timeline, full Gaussian, and point cloud. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { spawn } = require('node:child_process');

const root = path.resolve(process.argv[2]);
const output = path.resolve(process.argv[3]);
const browserTools = process.env.P1_BROWSER_TOOLS;
const chromium = require(path.join(browserTools, 'node_modules/playwright-core')).chromium;
const browserPath = path.join(browserTools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell');
const browserArgs = ['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const errors = [];
const interactions = {};
const listen = spawn('python3', ['-u', path.join(root, 'serve.py'), '--port', '0', '--root', root]);

async function main() {
  let browser;
  try {
    const port = await new Promise((resolve, reject) => {
      listen.stdout.on('data', data => {
        const match = data.toString().match(/127\.0\.0\.1:(\d+)\//);
        if (match) resolve(Number(match[1]));
      });
      listen.on('error', reject);
      listen.on('exit', code => reject(new Error('Local server exited ' + code)));
    });
    const base = 'http://127.0.0.1:' + port;
    browser = await chromium.launch({executablePath: browserPath, headless: true, args: browserArgs});
    const page = await browser.newPage({viewport: {width: 1180, height: 860}});
    page.on('pageerror', error => errors.push(String(error)));
    page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
    page.on('response', response => { if (response.status() >= 400) errors.push(response.url() + ': ' + response.status()); });

    await page.goto(pathToFileURL(path.join(root, 'index.html')).href);
    await page.waitForFunction(() => [...document.images].every(image => image.complete && image.naturalWidth === 512));
    assert.equal(await page.locator('#frame option').count(), 8);
    await page.selectOption('#frame', '1050');
    await page.selectOption('#layer', 'depth');
    await page.selectOption('#arm', 'A1_s42');
    await page.waitForFunction(() => [...document.images].every(image => image.complete && image.naturalWidth === 512));
    assert.equal(await page.locator('#treatment').getAttribute('src'), 'fixed/A1_s42/1050_depth.png');
    assert.match(await page.locator('#group').textContent(), /104,855/);
    interactions.fixed_view = {source: 'file URL', development_options: 8, frame: 1050, selected_layer: 'depth',
      selected_arm: 'A1_s42', dimensions: [512, 512]};
    await page.selectOption('#layer', 'render');
    await page.selectOption('#arm', 'A2_s42');
    await page.waitForFunction(() => [...document.images].every(image => image.complete && image.naturalWidth === 512));
    await page.screenshot({path: path.join(output, 'browser_fixed.png')});

    await page.goto(base + '/index.html');
    await page.waitForFunction(() => document.querySelector('video').readyState >= 1);
    await page.locator('button[data-time="60.833333"]').click();
    await page.waitForFunction(() => {
      const video = document.querySelector('video');
      return video.readyState >= 2 && !video.seeking && Math.abs(video.currentTime - 60.833333) < .04;
    });
    interactions.video = await page.locator('video').evaluate(video => ({
      time: video.currentTime, width: video.videoWidth, height: video.videoHeight, duration: video.duration
    }));
    assert.equal(interactions.video.width, 2048);
    assert.equal(interactions.video.height, 1024);
    assert.equal(interactions.video.duration, 65.5);

    const viewLink = await page.locator('#geometry a').getAttribute('href');
    await page.setViewportSize({width: 800, height: 600});
    await page.goto(new URL(viewLink + '&allowSoftware=1&benchmark=1&resolution=0.45', base).href,
      {waitUntil: 'domcontentloaded', timeout: 60000});
    await page.waitForFunction(() => window.viewerReady === true, null, {timeout: 180000});
    await page.evaluate(() => { window.manualCapture = true; window.viewer.referenceView(); });
    const gaussians = await page.evaluate(() => ({state: window.viewer.state, device: window.viewerDevice}));
    assert.equal(gaussians.state.gaussianCount, 698817);
    assert.equal(gaussians.state.representation, 'splat');
    await page.waitForFunction(() => parseFloat(getComputedStyle(document.querySelector('#loading')).opacity) < .01);
    await page.screenshot({path: path.join(output, 'browser_gaussians.png')});
    await page.keyboard.press('v');
    await page.waitForFunction(() => window.viewerReady && window.viewer.state.representation === 'points', null, {timeout: 90000});
    const cloud = await page.evaluate(() => window.viewer.state);
    assert.equal(cloud.points, true);
    interactions.viewer = {gaussians, cloud};
    await page.evaluate(() => window.viewer.referenceView());
    await page.waitForFunction(() => parseFloat(getComputedStyle(document.querySelector('#loading')).opacity) < .01);
    await page.screenshot({path: path.join(output, 'browser_points.png'), timeout: 90000});
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(output, 'browser_validation.json'),
      JSON.stringify({pass: true, browser: browserPath, browser_args: browserArgs, interactions, errors}, null, 2) + '\n');
  } catch (error) {
    if (browser) {
      const pages = browser.contexts()[0]?.pages() || [];
      if (pages[0]) {
        interactions.page_url = pages[0].url();
        interactions.debug_state = await pages[0].evaluate(() => ({device: window.viewerDevice, state: window.viewer?.state,
          ready: window.viewerReady, blocked: window.viewerBlocked, title: document.title, video: document.querySelector('video')?.outerHTML, videoTime: document.querySelector('video')?.currentTime})).catch(() => null);
      }
    }
    fs.writeFileSync(path.join(output, 'browser_validation.json'),
      JSON.stringify({pass: false, error: String(error), interactions, errors}, null, 2) + '\n');
    throw error;
  } finally {
    await browser?.close();
    listen.kill();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
