'use strict';
const el=id=>document.getElementById(id);
const data=window.round2Replay;
const nativeURL=window.round2Portable
  ? (location.protocol==='file:'?'http://127.0.0.1:8766/':new URL('./',location.href).href)+'viewer/?manifest=../visual/scene.json&quality=high&guided=1'
  : (location.protocol==='file:'?'http://127.0.0.1:8765':'')+'/fly2twin/viewer/?manifest=/fly2twin_work/s20/20261128_coverage/export/scene.json&quality=high&guided=1';
el('standalone').href=nativeURL;
el('bundle').hidden=Boolean(window.round2Portable);
if(window.round2Portable) el('omegaNotes').href='report.md';
for(const tab of document.querySelectorAll('[data-tab]')) tab.onclick=()=>{
  for(const item of document.querySelectorAll('[data-tab]')){
    const selected=item===tab;item.setAttribute('aria-pressed',String(selected));el(item.dataset.tab).hidden=!selected;
  }
  if(tab.dataset.tab==='scene'&&!el('native').hasAttribute('src')) el('native').src=nativeURL;
  if(tab.dataset.tab!=='film')document.querySelector('video').pause();
  if(tab.dataset.tab!=='sim')stopPlayback();
};
const layers={};for(const k of ['area','cloud']){const im=new Image();layers[k]=im;im.onload=()=>draw();im.src='replay/'+k+'.png';}
const resultNames={success:'到达',collision:'碰撞',timeout:'超时',out_of_bounds:'越界'};
const canvas=el('map'), ctx=canvas.getContext('2d'), depth=el('depth').getContext('2d');
const atlas=new Image();atlas.onload=()=>draw();
let timer=null,clockBase=0,startStep=0;
const xy=p=>[(p[0]-data.bounds[0])/(data.bounds[1]-data.bounds[0])*canvas.width,(data.bounds[3]-p[1])/(data.bounds[3]-data.bounds[2])*canvas.height];
function route(points,color,width,dashed=false){
 if(!points.length)return;ctx.beginPath();ctx.setLineDash(dashed?[6,5]:[]);points.forEach((p,i)=>{const [x,y]=xy(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();ctx.setLineDash([]);
}
function marker(p,color,label){const [x,y]=xy(p);ctx.fillStyle=color;ctx.strokeStyle='#122015';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,5.5,0,Math.PI*2);ctx.fill();ctx.stroke();if(label){ctx.strokeText(label,x+8,y-6);ctx.fillText(label,x+8,y-6);}}
function draw(){const ep=data.episodes[Number(el('episode').value)||0];if(!ep)return;const i=Number(el('step').value)||0, layer=el('layer').value;
 ctx.fillStyle='#121a16';ctx.fillRect(0,0,canvas.width,canvas.height);if(layers[layer]?.naturalWidth)ctx.drawImage(layers[layer],0,0,canvas.width,canvas.height);
 ctx.font='bold 16px sans-serif';route(ep.reference,'#b7cedc',1.7,true);route(ep.p.slice(0,i+1),'#ffd37e',3);
 marker(ep.start,'#97d674','起');marker(ep.goal,'#dc9dff','终');marker(ep.p[i],ep.collision[i]?'#ff654b':'#fff8db','');
 if(atlas.naturalWidth&&atlas.complete){depth.drawImage(atlas,(i%data.columns)*64,Math.floor(i/data.columns)*48,64,48,0,0,64,48);}
 const values=[['路线结局',resultNames[ep.result]||ep.result],['当前位置',ep.p[i].map(n=>n.toFixed(1)).join(', ')],['距观测点',ep.clearance[i].toFixed(2)+' 仿真米'],['距终点',ep.distance[i].toFixed(2)+' 仿真米'],['碰撞标记',ep.collision[i]?'有':'无']];
 el('stats').replaceChildren(...values.flatMap(([k,v])=>{const a=document.createElement('dt'),b=document.createElement('dd');a.textContent=k;b.textContent=v;return[a,b]}));
 el('time').value=(i*data.dt).toFixed(1)+' / '+((ep.p.length-1)*data.dt).toFixed(1)+' s';
 el('legend').textContent=(layer==='area'?data.areaLegend:'彩色点为保留的观测几何。')+' 虚线为网格参考路线，黄线为实际轨迹。';
}
function stopPlayback(){if(timer!==null){cancelAnimationFrame(timer);timer=null;}el('play').textContent='播放';}
function tick(){const ep=data.episodes[Number(el('episode').value)],i=Math.min(startStep+Math.floor((performance.now()-clockBase)/1000/data.dt),ep.p.length-1);el('step').value=i;draw();if(i===ep.p.length-1){stopPlayback();return;}timer=requestAnimationFrame(tick);}
el('play').onclick=()=>{if(timer!==null){stopPlayback();return;}if(el('step').value===el('step').max)el('step').value=0;startStep=Number(el('step').value);clockBase=performance.now();el('play').textContent='暂停';tick();};
function choose(){stopPlayback();const ep=data.episodes[Number(el('episode').value)];el('step').max=ep.p.length-1;el('step').value=0;depth.clearRect(0,0,64,48);atlas.src='replay/'+ep.atlas;draw();}
el('step').oninput=()=>{stopPlayback();draw();};el('layer').onchange=draw;el('episode').onchange=choose;
const kinds={positive_control:'空地对照',collision_control:'障碍对照',out_of_bounds_control:'边界对照'};
data.episodes.forEach((ep,i)=>el('episode').add(new Option((kinds[ep.kind]||('路线 '+(i+1)))+' · '+(resultNames[ep.result]||ep.result),i)));
el('rawlog').href=data.episodesPath;el('summary').textContent=data.summary;el('authority').textContent=data.authority;choose();
