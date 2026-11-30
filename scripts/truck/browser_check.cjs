const path = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const [base, run, out] = process.argv.slice(2);
const toolRoot=path.resolve(__dirname,'../../../fly2twin_work/progress/.browser');
const {chromium}=require(path.join(toolRoot,'node_modules/playwright-core'));
async function main() {
  fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({executablePath:path.join(toolRoot,'cft/chrome-headless-shell-linux64/chrome-headless-shell'),headless:true,
    args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  try {
    const p=await browser.newPage({viewport:{width:720,height:450}});const errors=[];
    p.setDefaultTimeout(90000);
    p.on('pageerror',e=>errors.push(e.message));p.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url());});
    await p.goto(base);const manifest=await (await p.request.get(base+run+'/asset/scene-web.json')).json();
    let video=null;
    if(await p.locator('video').count()) {
      const v=p.locator('video').first();
      await v.evaluate(async v=>{
        await new Promise((resolve,reject)=>{if(v.readyState>=1)return resolve();v.addEventListener('loadedmetadata',resolve,{once:true});v.addEventListener('error',()=>reject(new Error(v.error?.message)),{once:true});v.load()});
        v.currentTime=16;
      });
      await p.waitForFunction(()=>{const v=document.querySelector('video');return v.currentTime>=15 && v.readyState>=2},{},{timeout:30000});
      video=await v.evaluate(v=>({currentTime:v.currentTime,duration:v.duration,width:v.videoWidth,height:v.videoHeight}));
      await v.screenshot({path:path.join(out,'video.png')});
    }
    await p.goto(base+'viewer/?manifest=/'+run+'/asset/scene-web.json&quality=high&guided=1&allowSoftware=1&benchmark=1&resolution=.5');
    await p.waitForFunction(()=>window.viewerReady===true,{}, {timeout:120000});
    await p.evaluate(()=>{window.manualCapture=true;window.viewer.referenceView()});
    const before=await p.evaluate(()=>window.viewer.state);
    assert.equal(before.gaussianCount,manifest.gaussian_count);
    await p.screenshot({path:path.join(out,'gaussians.png')});
    await p.keyboard.down('w');
    try {await p.evaluate(()=>window.viewer.step(.3));} finally {await p.keyboard.up('w');}
    const moved=await p.evaluate(()=>window.viewer.state);
    await p.keyboard.press('v');
    await p.waitForFunction(()=>window.viewerReady && window.viewer.state.representation==='points',{}, {timeout:120000});
    const points=await p.evaluate(()=>window.viewer.state);await p.screenshot({path:path.join(out,'points.png')});
    const device=await p.evaluate(()=>window.viewerDevice);let surface=null;
    if((await p.request.get(base+run+'/surface/asset.json')).ok()) {
      await p.goto(base+'surface.html?run='+encodeURIComponent(run));
      await p.waitForFunction(()=>window.truckSurface?.triangles>0,{}, {timeout:90000});
      const canvas=p.locator('canvas');const bounds=await canvas.boundingBox();
      await canvas.click({position:{x:Math.floor(bounds.width/2),y:Math.floor(bounds.height/2)}});
      surface=await p.evaluate(()=>window.truckSurface);
      assert.ok(surface.queries>0);
      await p.locator('#wire').click();assert.equal(await p.locator('#wire').getAttribute('aria-pressed'),'true');
      await p.screenshot({path:path.join(out,'surface.png')});
    }
    const report={url:base,run,video,device,before,moved,points,surface,errors};
    fs.writeFileSync(path.join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
    assert.equal(errors.length,0);assert.ok(points.points);
    console.log(JSON.stringify({gaussians:before.gaussianCount,representation:points.representation,video,errors}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
