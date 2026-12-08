/* Run a file-backed browser replay using the existing Chromium installation. */
const assert = require("node:assert/strict");
const {writeFile, mkdir} = require("node:fs/promises");
const {basename, join, resolve} = require("node:path");
const {pathToFileURL} = require("node:url");

async function run() {
  const [media, browserRoot, output] = process.argv.slice(2).map(p=>resolve(p));
  assert(media && browserRoot && output, "Usage: node verify_view.cjs MEDIA_ROOT BROWSER_ROOT VERIFY_DIR");
  await mkdir(output);
  const {chromium} = require(join(browserRoot,"node_modules/playwright-core"));
  const browser = await chromium.launch({
    executablePath:join(browserRoot,"cft/chrome-headless-shell-linux64/chrome-headless-shell"),
    args:["--no-sandbox","--disable-gpu"], headless:true,
  });
  try {
    const context=await browser.newContext({viewport:{width:1280,height:1000},offline:true});
    const page=await context.newPage();
    const errors=[], external=[];
    page.on("pageerror",err=>errors.push(String(err)));
    page.on("request",request=>{
      if(!request.url().startsWith("file:") && !request.url().startsWith("data:"))external.push(request.url());
    });
    const url=file=>pathToFileURL(join(media,file)).href;
    await page.goto(url("index.html"));
    await page.waitForFunction(()=>document.querySelector("#case-select").options.length===15);
    assert.match(await page.locator("#closure").textContent(),/0\.45 mm/);
    assert.equal(await page.locator("#replans").textContent(),"4 / 4");
    assert.equal(await page.locator("#refusal").textContent(),"8 / 8");
    assert.equal(await page.locator("#collisions").textContent(),"0 / 6");
    const paint = ()=>page.locator("#map").evaluate(c=>c.toDataURL());
    await page.waitForFunction(()=>{
      const c=document.querySelector("#map").getContext("2d");
      const data=c.getImageData(0,0,480,360).data;
      return data.some((v,i)=>i%4===1 && (v===177 || v===120));
    });
    const afterLoad=await paint();
    await page.locator("#play").click();
    await page.waitForFunction(()=>+document.querySelector("#seek").value>20);
    await page.locator("#play").click();
    await page.locator("#seek").evaluate(el=>{
      el.value=(+el.max*.93).toFixed(0);
      el.dispatchEvent(new Event("input"));
    });
    assert.notEqual(await paint(),afterLoad);
    const afterSeek=await paint();
    await page.locator("#inflation").uncheck();
    assert.notEqual(await paint(),afterSeek);
    await page.locator("#inflation").check();
    await page.screenshot({path:join(output,"closed_loop.png"), fullPage:true});
    await page.selectOption("#case-select","alternative_1");
    assert.match(await page.locator("#description").textContent(),/替代路线执行通过/);
    assert.equal(await page.locator("#play").isDisabled(),false);
    await page.selectOption("#case-select","narrow_passage");
    assert.match(await page.locator("#description").textContent(),/0.42 m/);
    for(const id of ["P14","P18","dead_end"]){
      await page.selectOption("#case-select",id);
      assert.equal(await page.locator("#play").isDisabled(),true);
      assert.match(await page.locator("#readout").textContent(),/规划拒绝/);
    }
    await page.screenshot({path:join(output,"dead_end.png"), fullPage:true});
    await page.locator("#rgb-detail summary").click();
    await page.waitForFunction(()=>[...document.querySelectorAll("#rgb img")].every(i=>i.complete&&i.naturalWidth>0));
    assert.equal(await page.locator("#rgb img").count(),3);
    assert.deepEqual(errors,[]);
    assert.deepEqual(external,[]);
    await page.goto(url("patrol.mp4"));
    await page.waitForFunction(()=>document.querySelector("video")?.readyState>=2);
    const video=await page.locator("video").evaluate(async v=>{
      v.muted=true;
      await v.play();
      return {width:v.videoWidth,height:v.videoHeight,duration_s:v.duration};
    });
    await page.waitForFunction(()=>document.querySelector("video").currentTime>0.5);
    assert.equal(video.width,1280);
    assert.equal(video.height,720);
    const result={status:"PASS",browser_version:browser.version(),file:basename("index.html"),
      file_protocol:true,offline_context:true,case_options_n:15,rgb_stills_n:3,external_requests:external,
      errors,play_advances:true,scrub_changes_map:true,footprint_toggle_changes_map:true,
      replans_and_rejections_accessible:true,mp4_playback:video};
    await writeFile(join(output,"browser_receipt.json"),JSON.stringify(result,null,2)+"\n");
    console.log(result);
  } finally {
    await browser.close();
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
