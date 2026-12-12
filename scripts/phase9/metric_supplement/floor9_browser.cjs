'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {fileURLToPath, pathToFileURL} = require('node:url');

async function run() {
    const [input, result, tools] = process.argv.slice(2);
    const {chromium} = require(path.resolve(tools, 'node_modules/playwright-core'));
    const browser = await chromium.launch({
        executablePath: path.resolve(tools, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
        args: ['--no-sandbox', '--disable-dev-shm-usage'],
    });
    try {
        const page = await browser.newPage({viewport: {width: 1280, height: 880}});
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        await page.goto(pathToFileURL(path.resolve(input)).href, {waitUntil: 'domcontentloaded'});
        const state = [];
        async function check(image, expectedStatus) {
            const info = await page.locator('#overlay').evaluate(async node => {
                await node.decode();
                return {src: node.src, width: node.naturalWidth, height: node.naturalHeight};
            });
            assert(info.src.endsWith(image), info.src);
            assert(info.width === 1280);
            const text = await page.locator('#status').textContent();
            assert(text.includes(expectedStatus), text);
            state.push({...info, evidence: text});
        }
        await check('high_32.jpg', '时间留出');
        await page.locator('#window').selectOption('low');
        for (let i = 0; i < 5; i++) {
            await page.locator('#next').click();
        }
        await check('low_37.jpg', '时间留出');
        await page.locator('#rect').check();
        await check('37_stereo.jpg', '时间留出');
        await page.locator('#rect').uncheck();
        await page.locator('#pair').focus();
        await page.keyboard.press('Home');
        await check('00_stereo.jpg', '缺少完整 FAST-LIO 位姿括号');
        const links = await page.locator('aside a[href]').evaluateAll(nodes => nodes.map(a => a.href));
        for (const locator of links) {
            const info = await fs.stat(fileURLToPath(locator));
            assert(info.isFile());
        }
        const media = await page.locator('video').evaluate(async video => {
            video.muted = true;
            await video.play();
            await new Promise(resolve => setTimeout(resolve, 350));
            video.pause();
            const advance = video.currentTime;
            video.currentTime = 7;
            await new Promise(resolve => video.addEventListener('seeked', resolve, {once: true}));
            return {width: video.videoWidth, height: video.videoHeight, seconds: video.duration, advance,
                    seek_seconds: video.currentTime};
        });
        assert(media.width === 1280 && media.height === 1012 && media.advance > 0 && media.seek_seconds === 7);
        assert.deepEqual(errors, []);
        await fs.writeFile(result, JSON.stringify({file_access: true, checked_images: state,
                                                     evidence_links: links.length, media, page_errors: errors}, null, 2) + '\n');
    } finally {
        await browser.close();
    }
}
run().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
