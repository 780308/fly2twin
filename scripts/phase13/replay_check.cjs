// Usage: NODE_PATH=... CHROME=... node scripts/phase13/replay_check.cjs <output directory>
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const out = process.argv[2];
fs.mkdirSync(out, {recursive: true});

async function trial(browser,width,height,full) {
  const page = await browser.newPage({viewport:{width,height}, offline:true});
  const errors = [], log={width,height};
  page.on("pageerror", e=>errors.push(e.message));
  page.on("requestfailed", r=>{
    if (!r.url().endsWith(".mp4") || r.failure()?.errorText!=="net::ERR_ABORTED") errors.push([r.url(),r.failure()]);
  });
  page.on("request", r=>{if(!r.url().startsWith("file:")) errors.push(r.url());});
  page.setDefaultTimeout(12000);
  await page.goto(pathToFileURL(path.resolve("study/phase13/replay/index.html")).href);
  const shot=async id=>{
    await page.evaluate(async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()));});
    const size=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
    assert.ok(size[0]<=size[1]+1, "overflow "+id+" "+size);
    await page.screenshot({path:path.join(out,id+"-"+width+".png"),fullPage:true});
  };
  await page.waitForFunction(()=>document.querySelector("video").readyState>=2 && !document.querySelector("video").seeking);
  const seek=async tick=>{
    await page.click('[data-jump="'+tick+'"]');
    await page.waitForFunction(t=>{
      const v=document.querySelector("video");
      return v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-t/120)<.002 &&
        document.querySelector("#clock").innerText.includes(String(t));
    },tick);
  };
  await seek(412);
  const {PNG}=require("pngjs");
  const frame=PNG.sync.read(await page.locator("video").screenshot());
  const lit=frame.data.reduce((n,x,i)=>n+(i%4!==3&&x>80?1:0),0)/(frame.width*frame.height*3);
  log.video=await page.locator("video").evaluate(v=>[v.videoWidth,v.videoHeight,v.duration]);
  log.litFraction=lit;
  assert.deepEqual(log.video.slice(0,2),[1920,1080]);
  assert.ok(Math.abs(log.video[2]-602/30)<.005 && lit>.03);
  await shot("drive");
  await seek(440);await seek(1124);await seek(2404);
  await seek(0);
  await page.evaluate(()=>document.querySelector("video").play());
  await page.waitForFunction(()=>Number(document.querySelector("#scrub").value)>4);
  await page.click('a[href="#vision"]');
  assert.ok(await page.evaluate(()=>document.querySelector("video").paused));
  await page.waitForSelector("#vTitle");
  assert.match(await page.innerText("#vTitle"),/007/);
  await page.locator("canvas").first().click({position:{x:28,y:33}});
  assert.match(await page.innerText("#zText"),/原像素/);
  await shot("vision");
  await page.selectOption("#vFilter","gain");
  assert.equal(await page.locator("#vId option").count(),3);
  await page.click("#vNext");
  assert.match(await page.innerText("#interpret"),/5.3 mm/);
  await page.selectOption("#vSet","fr3_dev");
  await page.selectOption("#vFilter","missing");
  assert.equal(await page.locator("#vId option").count(),26);
  await page.selectOption("#vSet","fr1_dev");
  assert.ok(await page.isHidden("#vDetail"));
  log.queries=await page.evaluate(async full=>{
    const field=document.querySelector("#vId");
    const val=(s,v)=>{const t=document.querySelector(s);t.value=v;t.dispatchEvent(new Event("change"));};
    let n=0,depth=0;
    val("#vFilter","all");
    for (const s of Object.keys(window.EXPERIMENT.visuals)){
      val("#vSet",s);
      for(const opt of [...field.options]){
        val("#vId",opt.value);
        if (full) await document.querySelector("#rgb").decode();
        if (!document.querySelector("#depthProbe").hidden) depth++;
        if (document.querySelectorAll("#rank tr").length!==5) throw Error(opt.value);
        n++;
      }
    }
    return {n,depth};
  },full);
  assert.deepEqual(log.queries,{n:100,depth:12});
  await page.click('a[href="#paths"]');
  assert.match(await page.innerText("#example"),/49.5/);
  await page.selectOption("#pFilter","held");
  assert.equal(await page.locator("#pId option").count(),4);
  await page.selectOption("#pSplit","confirm");
  assert.ok(await page.isHidden("#pDetail"));
  await page.click('[data-case="icl s2-08"]');
  assert.match(await page.innerText("#routes"),/0.4363/);
  assert.equal(await page.locator("#map polyline").count(),4);
  await shot("paths");
  log.paths=await page.evaluate(()=>{
    const change=(id,value)=>{const t=document.getElementById(id);t.value=value;t.dispatchEvent(new Event("change"));};
    let n=0;
    for (const sc of ["fr1","fr3","icl"]) for (const split of ["dev","confirm"]) {
      change("pScene",sc);change("pSplit",split);
      for(const opt of [...document.getElementById("pId").options]){
        change("pId",opt.value);
        if (/undefined|NaN/.test(document.getElementById("pDetail").innerHTML)) throw Error(opt.value);
        n++;
      }
    }
    return n;
  });
  assert.equal(log.paths,192);
  await page.click('a[href="#low"]');await shot("low");
  await page.close();
  assert.deepEqual(errors,[]);
  return log;
}

(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-gpu","--disable-background-networking"]});
  try {
    const result={version:browser.version(),screens:[await trial(browser,1320,950,true),await trial(browser,390,844,false)]};
    fs.writeFileSync(path.join(out,"checks.json"),JSON.stringify(result,null,2)+"\n");
    console.log(result);
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
