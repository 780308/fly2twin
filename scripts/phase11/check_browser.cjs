// Run with the existing browser installation, against a deployed or local index.
const [tools, url] = process.argv.slice(2);
const {chromium} = require(`${tools}/node_modules/playwright-core`);
(async () => {
  const browser = await chromium.launch({
    executablePath: `${tools}/cft/chrome-headless-shell-linux64/chrome-headless-shell`,
    args: ['--no-sandbox','--no-proxy-server']
  });
  try {
    for (const width of [375,1280]) {
      const page = await browser.newPage({viewport:{width,height:850}});
      await page.goto(url);
      const clips = page.locator('.clips a');
      if (await clips.count() !== 4) throw Error('Expected four movies');
      for (const clip of await clips.all()) {
        await clip.click();
        await page.waitForFunction(() => {
          const video = document.querySelector('video');
          return video.currentSrc === document.querySelector('[aria-current=true]').href &&
            video.currentTime > 0.15 && !video.paused && video.videoWidth > 0;
        });
        console.log(width, await page.locator('video').evaluate(v=>[v.currentSrc,v.videoWidth,v.duration]));
      }
      if (await page.evaluate(()=>document.documentElement.scrollWidth > innerWidth)) throw Error('Overflow');
      await page.close();
    }
  } finally {
    await browser.close();
  }
})();
