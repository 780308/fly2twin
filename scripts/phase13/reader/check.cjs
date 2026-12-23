// Usage: node scripts/phase13/reader/check.cjs <unpacked Fly2Twin-Phase13> <new result directory>
const fs = require("node:fs"), path = require("node:path");
const {pathToFileURL,fileURLToPath} = require("node:url");
const assert = require("node:assert/strict");
const {chromium} = require("playwright-core");
const root = path.resolve(process.argv[2]), out = path.resolve(process.argv[3]);
fs.mkdirSync(out);
const points = ["index.html","study/phase13/learn/02_coordinates.html",
 "study/phase13/README.html","docs/pipeline/phase13_pipeline.html","study/phase13/replay/guide.html"];
const address = key => pathToFileURL(path.join(root,key)).href;

async function run(browser, width, height) {
  const page = await browser.newPage({offline:true, viewport:{width,height}});
  const stats = {width,height,pages:0,links:0,anchors:0,images:0,diagrams:0,tables:0};
  const errors = [], map = new Map(), fragments = [];
  page.setDefaultTimeout(12000);
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",r=>{ if(!r.url().startsWith("file:"))errors.push(r.url()); });
  page.on("requestfailed",r=>{
    if(!r.url().endsWith(".mp4")||r.failure()?.errorText!=="net::ERR_ABORTED")errors.push([r.url(),r.failure()]);
  });
  for (const key of fs.readdirSync(root,{recursive:true}).filter(f=>f.endsWith(".html")).sort()) {
    await page.goto(address(key));
    await page.evaluate(async()=>{
      await document.fonts.ready;
      await Promise.all(Array.from(document.images).filter(im=>im.src).map(im=>im.decode()));
    });
    const z = await page.evaluate(()=>({
      images:document.images.length, diagrams:document.querySelectorAll("figure img").length,
      tables:document.querySelectorAll("table").length, width:document.documentElement.scrollWidth,
      title:document.title, h1:document.querySelectorAll("h1").length,
      links:[...document.querySelectorAll("[href], [src], [poster]")].flatMap(e=>
        ["href","src","poster"].filter(k=>e.getAttribute(k)).map(k=>new URL(e.getAttribute(k),document.baseURI).href)),
      ids:[...document.querySelectorAll("[id]")].map(e=>e.id)
    }));
    if(z.width>width+1||!z.title||z.h1<1)errors.push([key,z.width,z.title,z.h1]);
    map.set(key, new Set(z.ids));
    stats.pages++; stats.images+=z.images;stats.diagrams+=z.diagrams;stats.tables+=z.tables;
    for(const link of z.links) {
      const u = new URL(link);
      if (u.protocol!=="file:")continue;
      const dst = fileURLToPath(u), relative=path.relative(root,dst);
      if(relative.startsWith("..")||!fs.existsSync(dst))errors.push({key,link});
      if(u.hash&&relative.endsWith(".html")) fragments.push([key,relative,decodeURIComponent(u.hash.slice(1))]);
      stats.links++;
    }
    if(points.includes(key))await page.screenshot({path:path.join(out,width+"-"+points.indexOf(key)+".png")});
  }
  for (const [from,dest,id] of fragments) {
    if(!map.get(dest)?.has(id))errors.push({from,dest,id});
    stats.anchors++;
  }
  await page.goto(address("index.html"));
  stats.seconds = await page.locator("video").evaluate(async v=>{
    v.muted=true;await v.play();await new Promise(resolve=>v.addEventListener("timeupdate",resolve,{once:true}));
    v.pause();return v.currentTime;
  });
  assert.ok(stats.seconds>0);
  await page.getByRole("link",{name:/打开交互查看器/}).click();
  await page.locator("#drive").waitFor({state:"visible"});
  await page.getByRole("link",{name:/阅读首页/}).click();
  await page.getByRole("link",{name:/04\s+追一个像素/}).click();
  const zoom = page.locator("figure input").first();
  await zoom.check();
  stats.expansion = await page.locator("figure .stage").first().evaluate(el=>{
    el.scrollLeft=el.scrollWidth;
    return {width:el.clientWidth,expanded:el.scrollWidth,offset:el.scrollLeft};
  });
  assert.ok(stats.expansion.offset > 0 && stats.expansion.expanded>stats.expansion.width);
  await zoom.uncheck();
  await page.locator("figure details summary").first().click();
  await page.locator("figure details[open] code").first().waitFor({state:"visible"});
  await page.close();
  console.log(stats, errors);
  assert.equal(stats.diagrams,11);
  assert.deepEqual(errors,[]);
  return stats;
}

(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROME,args:["--disable-gpu","--disable-background-networking"]});
 try {
   const report={engine:b.version(),revision:fs.readFileSync(path.join(root,"REVISION.txt"),"utf8").trim(),
      checks:[await run(b,1320,950),await run(b,390,844)]};
   fs.writeFileSync(path.join(out,"reader.json"),JSON.stringify(report,null,2)+"\n");
 } finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
