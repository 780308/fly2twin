// One full-frame counterexample for each texture source, chosen by the logged worst LPIPS delta.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const [browserDir, run, output] = process.argv.slice(2);
if (!output) throw new Error('Usage: node counterexamples.cjs <browser tools> <run> <output.webp>');
const {chromium} = require(path.resolve(browserDir, 'node_modules/playwright-core'));
const read = p => JSON.parse(fs.readFileSync(path.join(run, p)));
const pairs = read('score_C1/decision.json').pairs;
const raw = read('run.json').raw, data = read('raw.json');
const plan = read('cameras/dev_plan.json').frames;
function image(root, file, sha) {
  const pixels = fs.readFileSync(path.join(root, file));
  assert.equal(createHash('sha256').update(pixels).digest('hex'), sha);
  return 'data:image/png;base64,' + pixels.toString('base64');
}
function row(arm, name) {
  const key = 'C1_' + arm + '_vs_C0_' + arm;
  const worst = pairs[key].worst_lpips_change;
  const f = plan.find(x => x.label === worst.view);
  assert.ok(f && f.split !== 'train' && worst.region === 'full');
  const files = [image(raw, f.rgb, data[f.rgb])];
  for (const variant of ['C0','C1']) {
    const folder = 'dev_' + variant + '_' + arm;
    const sample = read(folder + '/development_capture.json').frames.find(x => x.label === worst.view);
    files.push(image(path.join(run, folder), sample.file, sample.sha256));
  }
  const change = -100 * worst.lpips_relative_improvement;
  return {name, label:f.label, change:(change >= 0 ? '+' : '−') + Math.abs(change).toFixed(2) + '%', files};
}
(async () => {
  const rows = [row('RGB', '照片纹理'), row('H2', '高斯纹理')];
  const browser = await chromium.launch({
    executablePath:path.resolve(browserDir, 'cft/chrome-headless-shell-linux64/chrome-headless-shell'),
    args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage();
    const figure = await page.evaluate(async rows => {
      const board = document.createElement('canvas');
      board.width = 2000;
      board.height = 1262;
      const ctx = board.getContext('2d');
      ctx.fillStyle = '#0c1821';
      ctx.fillRect(0, 0, board.width, board.height);
      const word = (text, x, y, size, color = '#e8f5f9') => {
        ctx.font = '500 '+size+'px "Noto Sans CJK SC", sans-serif';
        ctx.fillStyle = color;
        ctx.fillText(text, x, y);
      };
      word('固定机位整图   /   各来源 LPIPS 变化最差的机位', 28, 48, 31);
      ['实拍参考', 'C0   单面单来源', 'C1   多视角融合'].forEach((s,i) => word(s, 24 + i*656, 105, 26, '#9adace'));
      for (let i = 0; i < rows.length; i++) {
        const entry = rows[i], y = 128 + i * 561;
        for (const [j, source] of entry.files.entries()) {
          const frame = new Image();
          frame.src = source;
          await frame.decode();
          if (frame.width !== 640 || frame.height !== 480) throw new Error('Wrong size');
          ctx.drawImage(frame, 24 + j*656, y);
        }
        word(entry.label+'     ·     '+entry.name+'     ·     C1 相对 C0 的 LPIPS 变化为 '+entry.change, 28, y + 525, 25);
      }
      return board.toDataURL('image/webp', .91);
    }, rows);
    assert.ok(figure.startsWith('data:image/webp;'));
    fs.writeFileSync(output, Buffer.from(figure.split(',')[1], 'base64'));
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
