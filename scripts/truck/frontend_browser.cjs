'use strict';
// Run against the local Truck showcase and confirm a real browser can fetch and draw the asset.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const workspace = path.resolve(__dirname,'../../../fly2twin_work');
const tools = path.join(workspace,'progress/.browser');
const {chromium} = require(path.join(tools,'node_modules/playwright-core'));
const {PNG} = require(path.join(tools,'node_modules/pngjs'));
const [scene, folder, base='http://127.0.0.1:8767/'] = process.argv.slice(2);
const browserPath = path.join(tools,'cft/chrome-headless-shell-linux64/chrome-headless-shell');

function picture(png, previous) {
  const im=PNG.sync.read(png), colors=new Set();
  let change=0,samples=0;
  for(let i=0;i<im.data.length;i+=4*23){
    const [r,g,b]=im.data.subarray(i,i+3);
    colors.add((r<<16)|(g<<8)|b);
    if(previous) change+=Math.abs(r-previous[i])+Math.abs(g-previous[i+1])+Math.abs(b-previous[i+2]);
    samples++;
  }
  return {colors:colors.size, change:change/(3*samples), pixels:im.data};
}

async function main() {
  const output=path.resolve(folder);
  fs.mkdirSync(output,{recursive:true});
  const errors=[],assets=[];
  const browser=await chromium.launch({executablePath:browserPath,headless:true,
    args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  try {
    const page=await browser.newPage({viewport:{width:720,height:450}});
    page.on('pageerror',e=>errors.push(e.message));
    page.on('response',r=>{if(/\.(spz|splat|ply|mp4|wasm)(?:\?|$)/.test(r.url())) assets.push({url:new URL(r.url()).pathname,status:r.status()})});
    await page.goto(base,{waitUntil:'domcontentloaded'});
    const href=await page.locator('a[href*="viewer/"]').evaluateAll((links,scene)=>links.map(x=>x.href).find(x=>x.includes(scene)),scene);
    assert(href,'No showcase link for this run');
    const video=await page.evaluate(async run=>{
      const v=[...document.querySelectorAll('video')].find(el=>el.src.includes('/'+run+'/'));
      if(!v) return null;
      function event(name) {
        return new Promise((resolve,reject)=>{
          const timeout=setTimeout(()=>reject(new Error('Timed out waiting for '+name)),15000);
          v.addEventListener(name,()=>{clearTimeout(timeout);resolve()},{once:true});
        });
      }
      if(v.readyState<1) await event('loadedmetadata');
      const pending=event('seeked');
      v.currentTime=v.duration/3;
      await pending;
      const canvas=document.createElement('canvas');canvas.width=32;canvas.height=18;
      const ctx=canvas.getContext('2d');ctx.drawImage(v,0,0,32,18);
      const rgb=ctx.getImageData(0,0,32,18).data;
      const colors=new Set();
      for(let i=0;i<rgb.length;i+=4) colors.add((rgb[i]<<16)|(rgb[i+1]<<8)|rgb[i+2]);
      return {duration:v.duration,seek:v.currentTime,size:[v.videoWidth,v.videoHeight],sampled_colors:colors.size};
    },scene);
    if(video) assert(video.duration>0 && video.size[0]>0 && video.sampled_colors>32);
    const dest=new URL(href);
    // This browser runs software WebGL. Its renderer guard documents that explicit opt-in.
    dest.searchParams.set('allowSoftware','1');
    dest.searchParams.set('benchmark','1'); // Hold the requested high asset through a slow software draw.
    dest.searchParams.set('resolution','.5');
    await page.goto(dest.href,{waitUntil:'domcontentloaded'});
    await page.waitForFunction(()=>window.viewerReady && window.viewer?.state?.gaussianCount>0,undefined,{timeout:90000});
    await page.evaluate(()=>{window.manualCapture=true;window.viewer.referenceView()});
    await page.keyboard.press('h');
    await page.waitForTimeout(1500);
    const first=await page.evaluate(()=>window.viewer.state);
    const initial=picture(await page.screenshot({path:path.join(output,'reference.png'),timeout:60000}));
    await page.keyboard.down('w');
    try {
      await page.evaluate(()=>window.viewer.step(.3));
    } finally {await page.keyboard.up('w')}
    await page.waitForTimeout(900);
    const next=await page.evaluate(()=>window.viewer.state);
    const second=picture(await page.screenshot({path:path.join(output,'forward.png'),timeout:60000}),initial.pixels);
    const movement=Math.hypot(...first.camera.map((n,i)=>n-next.camera[i]));
    const source=JSON.parse(fs.readFileSync(path.join(workspace,'truck/runs',scene,'export/web-assets.json'),'utf8'));
    assert.equal(first.gaussianCount,source.high.gaussians);
    const model=await page.evaluate(async assetUrl=>{
      const response=await fetch(assetUrl);
      const data=await response.arrayBuffer();
      const hash=await crypto.subtle.digest('SHA-256',data);
      return {url:new URL(response.url).pathname,status:response.status,bytes:data.byteLength,
        sha256:[...new Uint8Array(hash)].map(byte=>byte.toString(16).padStart(2,'0')).join('')};
    },first.assetUrl);
    assert.equal(model.status,200);
    assert.equal(model.sha256,source.high.sha256);
    assert(initial.colors>200 && second.colors>200 && movement>.01 && second.change>1);
    assert.deepEqual(errors,[]);
    const result={scene,device:first.gpuName,softwareWebGL:true,highGaussians:first.gaussianCount,
      source,model,video,assets,referenceColors:initial.colors,forwardColors:second.colors,
      cameraMotionWorldUnits:movement,mean8bitColorDifference:second.change,errors,passed:true};
    fs.writeFileSync(path.join(output,'browser.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify(result));
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
