"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

const repository = path.resolve(__dirname, "../..");
const workspace = path.resolve(process.env.FLY2TWIN_WORK || path.join(repository, "..", "fly2twin_work"));
const progress = path.join(workspace, "progress");
const output = path.join(progress, "coverage", "browser-check");
const tool = name => require(path.join(progress, ".browser", "node_modules", name));
const url = process.env.FLY2TWIN_COVERAGE_URL || "http://127.0.0.1:8765/fly2twin_work/progress/coverage/index.html";
const local = pathToFileURL(path.join(progress, "coverage", "index.html")).href;
const chrome = process.env.FLY2TWIN_CHECK_CHROME || path.join(progress,
  ".browser", "cft", "chrome-headless-shell-linux64", "chrome-headless-shell");
const frameIds = [955, 956, 957, 958, 1049, 1050, 1051, 1052];

function monitor(page, errors) {
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", event => {
    if (event.type() === "error") errors.push(event.text());
  });
  page.on("response", response => {
    if (response.status() >= 400 && !response.url().endsWith("/favicon.ico")) errors.push(`${response.status()} ${response.url()}`);
  });
}

async function shownImages(page, id, errors) {
  const endings = [`${id}-rgb.png`, `${id}-baseline${errors ? "-error" : ""}.png`,
    `${id}-coverage${errors ? "-error" : ""}.png`];
  await page.waitForFunction(suffixes => [...document.querySelectorAll(".comparison img")].every((image, i) =>
    image.complete && image.currentSrc.endsWith("/" + suffixes[i]) &&
    image.naturalWidth === 512 && image.naturalHeight === 512), endings);
}

async function playback(page) {
  const result = await page.locator("video").evaluate(async video => {
    video.muted = true;
    await video.play();
    await new Promise(resolve => setTimeout(resolve, 500));
    video.pause();
    const played = video.currentTime;
    const seeked = new Promise(resolve => video.addEventListener("seeked", resolve, {once: true}));
    video.currentTime = 19;
    await seeked;
    return {duration: video.duration, played, seekedTo: video.currentTime,
      width: video.videoWidth, height: video.videoHeight, error: video.error?.message};
  }, null, {timeout: 12000});
  assert(result.played > 0 && result.seekedTo === 19);
  assert(result.duration >= 30 && result.duration <= 45);
  assert.equal(result.error, undefined);
  return result;
}

async function review(browser, address, offline, result) {
  const context = await browser.newContext({
    viewport: offline ? {width: 820, height: 890} : {width: 1440, height: 1000},
    offline,
  });
  result.errors = [];
  result.remoteRequests = [];
  try {
    const page = await context.newPage();
    monitor(page, result.errors);
    if (offline) page.on("request", request => {
      if (/^https?:/.test(request.url())) result.remoteRequests.push(request.url());
    });
    const response = await page.goto(address);
    if (!offline) assert.equal(response.status(), 200);
    assert.equal(new URL(page.url()).protocol, offline ? "file:" : "http:");
    result.address = page.url();
    await page.getByRole("heading", {name: "补覆盖重训对照"}).waitFor();
    const snapshot = await page.locator("#coverage-data").evaluate(node => JSON.parse(node.textContent));
    assert.deepEqual(snapshot.frames.map(frame => frame.id), frameIds);
    assert.equal(await page.locator("#scores-table tbody tr").count(), 8);
    assert.equal(await page.locator("#summary article").count(), snapshot.has_alpha ? 3 : 2);
    result.verifiedFrames = [];
    for (const id of frameIds) {
      await page.locator("#frames").getByRole("button", {name: String(id), exact: true}).click();
      await page.getByRole("button", {name: "RGB 对照"}).click();
      await shownImages(page, id, false);
      await page.getByRole("button", {name: "像素误差"}).click();
      await shownImages(page, id, true);
      result.verifiedFrames.push(id);
    }
    assert(await page.locator("#error-key").isVisible());
    await page.locator("#frames").getByRole("button", {name: "1052"}).press("ArrowRight");
    await shownImages(page, 955, true);
    await page.locator("#scores-table").getByRole("button", {name: "1051"}).click();
    await shownImages(page, 1051, true);

    const timeline = page.locator("#timeline");
    await timeline.scrollIntoViewIfNeeded();
    const box = await timeline.boundingBox();
    const start = snapshot.route.points[0].id, end = snapshot.route.points.at(-1).id;
    await timeline.click({position: {x: 18 + (box.width - 36) * (958 - start) / (end - start), y: 17}});
    await shownImages(page, 958, true);

    if (!offline) {
      await page.locator("#frames").getByRole("button", {name: "1051"}).click();
      await shownImages(page, 1051, true);
      await page.locator("#review").screenshot({path: path.join(output, "fixed-errors.png")});
      await page.getByRole("button", {name: "RGB 对照"}).click();
      await shownImages(page, 1051, false);
      await page.locator("#review").screenshot({path: path.join(output, "fixed-rgb.png")});
      await page.locator("#route").screenshot({path: path.join(output, "training-route.png")});
      await page.locator(".hero").screenshot({path: path.join(output, "summary.png")});
      const response = await page.request.get(new URL("progress.mp4", address).href, {headers: {Range: "bytes=0-63"}});
      assert.equal(response.status(), 206);
      assert.equal((await response.body()).length, 64);
      result.rangeStatus = response.status();
    }
    result.video = await playback(page);
    if (!offline) await page.locator("video").screenshot({path: path.join(output, "video.png")});
    result.viewer = await page.locator("#native-viewer").evaluate(link => link.href);
    const native = new URL(result.viewer);
    assert.equal(native.port, "8765");
    assert.equal(native.searchParams.get("manifest"), snapshot.coverage.manifest);
    assert.equal(result.remoteRequests.length, 0, result.remoteRequests.join("\n"));
    assert.equal(result.errors.length, 0, result.errors.join("\n"));
    return {native, count: snapshot.coverage.gaussians};
  } finally {
    await context.close();
  }
}

async function framebuffer(page, name) {
  const image = await page.locator("#viewport canvas").evaluate(canvas => canvas.toDataURL("image/png"));
  const bytes = Buffer.from(image.split(",")[1], "base64");
  const {PNG} = tool("pngjs");
  const png = PNG.sync.read(bytes);
  const colors = new Set();
  let visible = 0;
  for (let n = 0; n < png.data.length; n += 4) {
    if (png.data[n + 3] > 0) {
      visible++;
      if (colors.size <= 300) colors.add(png.data.readUIntBE(n, 3));
    }
  }
  const evidence = {width: png.width, height: png.height, visible, colors: colors.size};
  assert(visible > 100 && colors.size > 20, JSON.stringify(evidence));
  fs.writeFileSync(path.join(output, name), bytes);
  return evidence;
}

async function nativeViewer(browser, target, result) {
  result.address = target.native.href;
  result.errors = [];
  const page = await browser.newPage({viewport: {width: 480, height: 320}, deviceScaleFactor: 1});
  monitor(page, result.errors);
  const testUrl = new URL(target.native);
  // The browser test uses software WebGL. Keep the published URL on its usual GPU path.
  for (const [key, value] of Object.entries({allowSoftware: 1, capture: 1, noBackdrop: 1, benchmark: 1, resolution: 0.7})) {
    testUrl.searchParams.set(key, String(value));
  }
  result.testAddress = testUrl.href;
  try {
    const response = await page.goto(testUrl.href);
    assert.equal(response.status(), 200);
    await page.waitForFunction(() => window.viewerReady || window.viewerBlocked ||
      document.querySelector("#error:not([hidden])")?.textContent, null, {timeout: 110000});
    const status = await page.evaluate(() => ({
      device: window.viewerDevice, state: window.viewer?.state,
      problem: window.viewerBlocked || document.querySelector("#error:not([hidden])")?.textContent,
    }));
    result.gaussians = status;
    assert(status.state?.ready, JSON.stringify(status));
    assert.equal(status.state.quality, "high");
    assert.equal(status.state.guard, true);
    assert.equal(status.state.representation, "splat");
    assert(status.state.assetUrl.endsWith("/gaussians.ply"));
    assert.equal(status.state.gaussianCount, target.count);
    result.gaussianFramebuffer = await framebuffer(page, "native-sh3.png");
    await page.keyboard.press("v");
    await page.waitForFunction(() => window.viewer?.state.ready && window.viewer.state.representation === "points",
      null, {timeout: 110000});
    result.points = await page.evaluate(() => window.viewer.state);
    assert(result.points.assetUrl.endsWith("/cloud.ply"));
    result.pointFramebuffer = await framebuffer(page, "native-points.png");
    assert.equal(result.errors.length, 0, result.errors.join("\n"));
  } finally {
    await page.close();
  }
}

async function main() {
  fs.mkdirSync(output, {recursive: true});
  const browser = await tool("playwright-core").chromium.launch({
    executablePath: chrome, headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu-compositing", "--use-gl=angle",
      "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu-sandbox", "--disable-background-networking"],
  });
  const result = {browser: browser.version(), http: {}, offline: {}, native: {}};
  try {
    const target = await review(browser, url, false, result.http);
    await review(browser, local, true, result.offline);
    await nativeViewer(browser, target, result.native);
    result.pass = true;
  } catch (error) {
    result.pass = false;
    result.failure = error.stack;
    throw error;
  } finally {
    await browser.close();
    fs.writeFileSync(path.join(output, "check.json"), JSON.stringify(result, null, 2) + "\n");
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
