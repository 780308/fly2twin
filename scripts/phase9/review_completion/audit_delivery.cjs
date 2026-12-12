'use strict';
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const [pack, tools, receipt] = process.argv.slice(2).map(p=>path.resolve(p));
const {chromium}=require(path.join(tools,'node_modules/playwright-core'));
const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json','.mp4':'video/mp4','.webp':'image/webp','.png':'image/png','.jpg':'image/jpeg','.csv':'text/csv','.txt':'text/plain'};
const server=http.createServer((q,r)=>{
  const u=new URL(q.url,'http://localhost'); let file=path.resolve(pack,'.'+decodeURIComponent(u.pathname));
  try {
    if (!file.startsWith(pack+path.sep) && file!==pack) throw new Error('out of tree');
    if(fs.statSync(file).isDirectory()) file=path.join(file,'index.html');
    const {size}=fs.statSync(file); const m=q.headers.range?.match(/^bytes=(\d+)-(\d+)?$/);
    r.setHeader('Content-Type',mime[path.extname(file)]||'application/octet-stream'); r.setHeader('Accept-Ranges','bytes');
    const start=m?+m[1]:0, end=m&&m[2]?Math.min(size-1,+m[2]):size-1;
    r.setHeader('Content-Length',end-start+1);
    if(m){r.statusCode=206;r.setHeader('Content-Range',`bytes ${start}-${end}/${size}`);}
    if(q.method==='HEAD') r.end(); else fs.createReadStream(file,{start,end}).pipe(r);
  } catch(e) { r.statusCode=404;r.end(String(e)); }
});
function digest(buf){return crypto.createHash('sha256').update(buf).digest('hex');}
async function vid(v){
 return v.evaluate(async el=>{
    if (el.readyState<1) await new Promise((resolve,reject)=>{
      el.addEventListener('loadedmetadata',resolve,{once:true}); el.addEventListener('error',()=>reject(new Error(el.error.message)),{once:true});
      setTimeout(()=>reject(new Error('video timeout')),10000);
    });
    el.muted=true; el.currentTime=el.duration*.6;
    await new Promise((resolve,reject)=>{el.addEventListener('seeked',resolve,{once:true});setTimeout(()=>reject(new Error('seek timeout')),8000);});
    const from=el.currentTime;
    await el.play(); await new Promise(resolve=>setTimeout(resolve,220)); el.pause();
    return {src:new URL(el.currentSrc).pathname,duration:el.duration,width:el.videoWidth,height:el.videoHeight,seek:from,advance:el.currentTime-from};
 });
}
async function img(node){return node.evaluate(async el=>{await el.decode();return {src:new URL(el.src).pathname,width:el.naturalWidth,height:el.naturalHeight};});}
async function result(){
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const base=`http://127.0.0.1:${server.address().port}`;
  const b=await chromium.launch({executablePath:path.join(tools,'cft/chrome-headless-shell-linux64/chrome-headless-shell'),args:['--no-sandbox','--disable-dev-shm-usage','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  const errs=[], replies=[], info={package:path.basename(pack),home:[],t3:[],floor:[],outdoor:[],viewers:[]};
  const page=await b.newPage({viewport:{width:1180,height:810}});
  page.on('pageerror',e=>errs.push(e.message));
  page.on('response',r=>{if(r.status()>=400) errs.push(`${r.status()} ${r.url()}`);if(r.url().includes('.ply'))replies.push({url:new URL(r.url()).pathname,status:r.status(),size:+r.headers()['content-length']});});
  const dump=()=>fs.writeFileSync(receipt,JSON.stringify({...info,errs,replies},null,2)+'\n');
  try {
    await page.goto(base+'/index.html');
    const buttons=page.locator('button[data-i]');
    for(let i=0;i<await buttons.count();i++){
      await buttons.nth(i).click();
      const v=await vid(page.locator('#film'));
      assert(v.advance>.04 && v.width>=640 && v.duration>=20);
      const direct=await page.locator('#direct').evaluate(a=>new URL(a.href).pathname);
      assert.equal(v.src,direct);
      assert.equal(await page.locator('button[aria-pressed=true]').count(),1);
      info.home.push(v);
    }
    dump();
    const children=await page.locator('div.grid section a').evaluateAll(links=>links.map(l=>l.href));
    assert.equal(children.length,4);
    await page.goto(children[1]); await page.locator('button[data-video="top_down_long_route.mp4"]').click();
    info.first=await vid(page.locator('#long')); assert(info.first.src.endsWith('top_down_long_route.mp4'));
    await page.goto(children[0]);
    assert.equal(await page.locator('#frame option').count(),91);
    for (const [key,view] of [['070','error'],['056','roi'],['078','depth']]) {
      await page.selectOption('#frame',key);
      await page.selectOption('#display',view);
      const visual=await img(page.locator('#panel'));
      assert(visual.src.endsWith(`/extra/${key}_${view}.webp`));
      info.t3.push({...visual,text:await page.locator('#frameDetail').textContent()});
    }
    await page.selectOption('#split','legacy'); assert.equal(await page.locator('#frame option').count(),91);
    info.t3Film=await vid(page.locator('video'));
    const manifests=await page.locator('a[href^="viewer/"]').evaluateAll(nodes=>nodes.map(x=>x.href));
    await page.goto(children[2]);
    const floorImage=page.locator('#overlay');
    info.floor.push({...await img(floorImage),status:await page.locator('#status').textContent()});
    await page.selectOption('#window','low');await page.locator('#next').click({clickCount:1});
    await page.locator('#pair').evaluate(el=>{el.value='37';el.dispatchEvent(new Event('input'));});
    const low=await img(floorImage); assert(low.src.endsWith('low_37.jpg'));
    info.floor.push({...low,status:await page.locator('#status').textContent()});
    await page.locator('#rect').check(); assert((await img(floorImage)).src.endsWith('37_stereo.jpg'));
    info.floorFilm=await vid(page.locator('video'));
    await page.goto(children[3]);
    assert.equal(await page.locator('#frames option').count(),12);
    for(const frame of ['925','949','1060','1080']){
      await page.selectOption('#frames',frame);
      const imgs=page.locator('#holdImages img');const out=[];
      for(let j=0;j<await imgs.count();j++) out.push(await img(imgs.nth(j)));
      assert(frame==='1060'?out.length===0:out.length>=2);
      info.outdoor.push({frame,images:out,text:await page.locator('#holdNote').textContent()});
    }
    info.outdoorFilm=await vid(page.locator('video'));
    dump();
    await page.addInitScript(()=>{window.manualCapture=true;});
    async function canvas(){
      await page.evaluate(()=>window.viewer.step(0));
      await page.waitForTimeout(300);
      const s=await page.locator('#viewport canvas').evaluate(el=>{window.viewer.step(0);return el.toDataURL();});
      assert(s.length>3500);return digest(s);
    }
    for (const [i,src] of manifests.entries()){
      await page.goto(src+'&allowSoftware=1&capture&benchmark&fixedResolution&resolution=0.3',{waitUntil:'domcontentloaded'});
      await page.waitForFunction(()=>window.viewerReady&&window.viewer.state.gaussianCount===906517,null,{timeout:120000});
      const before=await canvas();
      await page.locator('#scenes button').nth(1).click();
      await page.waitForFunction(()=>window.viewerReady&&window.viewer.state.gaussianCount===977383,null,{timeout:120000});
      const gaussian=await canvas();
      assert.notEqual(gaussian,before);
      const motion=await page.evaluate(()=>{const p=window.viewer.state.position;window.viewer.moveBy([.09,0,0],4);return [p,window.viewer.state.position]});
      assert(Math.hypot(...motion[0].map((x,k)=>x-motion[1][k]))>.02);
      assert.notEqual(await canvas(),gaussian);
      await page.keyboard.press('v');
      await page.waitForFunction(()=>window.viewerReady&&window.viewer.state.ready&&window.viewer.state.representation==='points',null,{timeout:120000});
      const pts=await page.evaluate(()=>({file:new URL(window.viewer.state.assetUrl).pathname,renderer:window.viewerDevice}));
      assert(pts.file.endsWith(i?'visible_depth.ply':'cloud.ply'));
      const points=await canvas(); assert.notEqual(points,gaussian);
      info.viewers.push({url:src,gaussian,points,motion,...pts}); dump();
    }
    assert.deepEqual(errs,[]);
    info.passed=true; dump();
  } finally {await b.close(); server.closeAllConnections(); server.close();}
}
result().catch(err=>{console.error(err);process.exitCode=1;});
