"use strict";
const { clock, paths, visuals, depths } = window.EXPERIMENT;
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const fmt = (x, digits=2, scale=1) => x === "" || x == null ? "—" : (Number(x)*scale).toFixed(digits);
const pct = x => fmt(x,1,100)+"%";
const jump = t => {
  const n = Math.max(0,Math.min(601,Math.round(t/4)));
  $("movie").pause();
  if ($("movie").readyState) $("movie").currentTime = (n+.03)/30;
  showTick(n);
};
const phase = {settle:"稳定",drive:"行驶",turn:"转向",brake:"制动",stop:"停车"};
function showTick(n) {
  const s = clock[n];
  $("scrub").value=n;
  const cells = [
    ["P · "+(phase[s.phase]||s.phase),s.tick],
    ["时刻",fmt(n/30,3)+" s"],["已走",fmt(s.path_m,3)+" m"],
    ["地图净距",fmt(s.map_gap_m,1,1000)+" mm"],
    ["A / B 覆盖",pct(s.mesh_coverage)],["C 覆盖",pct(s.gaussian_coverage)]
  ];
  $("clock").innerHTML=cells.map(([k,v])=>`<div><span>${k}</span>${v}</div>`).join("");
}
const video = $("movie");
function updateClock(time=video.currentTime) {
  showTick(Math.max(0,Math.min(601,Math.floor(time*30+0.0001))));
}
function track() {
  if (video.paused || video.ended) return;
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback((_,info)=>{
    if (!video.paused) {updateClock(info.mediaTime); track();}
  });
  else requestAnimationFrame(()=>{updateClock(); track();});
}
video.onplay=track;
video.onseeked=video.onpause=()=>updateClock();
video.onended=()=>showTick(601);
video.onerror=()=>{$("videoError").hidden=false;};
if (video.error) video.onerror();
if (video.readyState) jump(412);
else video.onloadedmetadata=()=>jump(4*Number($("scrub").value));
$("scrub").oninput=()=>jump(4*Number($("scrub").value));
all("[data-jump]").forEach(b=>b.onclick=()=>jump(Number(b.dataset.jump)));
showTick(103);
function route() {
  const id=["vision","paths","low"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "drive";
  if (id!=="drive") video.pause();
  all("section").forEach(s=>s.hidden=s.id!==id);
  all("nav a").forEach(a=>a.hash==="#"+id ? a.setAttribute("aria-current","page") : a.removeAttribute("aria-current"));
}
window.addEventListener("hashchange",route);
route();

function setOptions(field, list, prefer) {
  field.replaceChildren(...list.map(k=>new Option(k,k)));
  if (list.includes(prefer)) field.value=prefer;
  field.disabled=!list.length;
  if (field.disabled) field.append(new Option("无符合样本",""));
}
function hit(s) {
  return s==="True"?'<b class="pass">命中</b>':'<span class="fail">未中</span>';
}
const arms=["photo","A","B","C","VR"];
const labels={photo:"实拍",A:"A",B:"B",C:"C",VR:"VR"};
const frameKey = name=>$("vSet").value.split("_")[0]+"_"+name;
function visionList(prefer) {
  const s=$("vSet").value, v=visuals[s], which=$("vFilter").value;
  const keys=Object.keys(v);
  const list=keys.filter(k=>{
    const row=v[k];
    if (which==="missing") return row.A.matchable==="False";
    if (which==="gain") return row.A.top1==="False" && row.C.top1==="True";
    if (which==="probe") return !!depths[frameKey(k)];
    return true;
  });
  setOptions($("vId"),list,prefer || $("vId").value);
  $("vCsv").href="../visual/"+s+".csv";
  $("vDetail").hidden=!list.length;
  $("vPrev").disabled=$("vNext").disabled=list.length<2;
  const count = a=>keys.filter(k=>v[k][a].top1==="True").length;
  const eligible=keys.filter(k=>v[k].A.matchable==="True").length;
  $("vGroup").textContent=`全组 ${keys.length} 张，图库有合格位姿 ${eligible} 张。首位命中 A ${count("A")}、B ${count("B")}、C ${count("C")}、实拍 ${count("photo")}。筛选后 ${list.length} 张。`;
  if (list.length) vision();
}
function vision() {
  const id=$("vId").value, row=visuals[$("vSet").value][id];
  const key=frameKey(id);
  $("rgb").src="views/"+key+".webp";
  $("vTitle").textContent=id+"　·　同位姿对照";
  $("match").textContent=`冻结图库中有 ${row.A.eligible_count} 个候选满足位姿容差。`;
  $("rank").innerHTML=arms.map(a=>{
    const r=row[a];
    return `<tr><td class="c${a}">${labels[a]}</td><td>${r.best}　${hit(r.top1)}</td><td>${fmt(r.translation_m,4)}</td><td>${fmt(r.rotation_deg,1)}</td><td title="${r.first_five}">${hit(r.top5)}</td></tr>`;
  }).join("");
  $("scores").innerHTML=arms.slice(1).map(a=>{
    const r=row[a];
    return `<tr><td class="c${a}">${a}</td><td>${fmt(r.psnr_db)}</td><td>${fmt(r.lpips_alex,3)}</td><td title="${r.paired}/${r.measured}">${r.coverage?pct(r.coverage):"—"}</td><td>${fmt(r.depth_mae_m,1,1000)}</td></tr>`;
  }).join("");
  let note = `A 与 C 的首位命中判定相同。C 的前五候选为 ${row.C.first_five}。`;
  if (row.A.matchable==="False") note="没有候选同时满足两项容差。即使识别器选中最近的机位，也无法在这组图库得分。";
  else if (row.A.top1!==row.C.top1) note=`A 选择 ${row.A.best}，C 选择 ${row.C.best}。`+
    (Number(row.A.translation_m)<.51 && Number(row.A.translation_m)>.5 ?
     `A 仅超过距离容差 ${fmt(Number(row.A.translation_m)-.50,1,1000)} mm。`:"C 在此处多得到一次命中。");
  $("interpret").textContent=note;
  $("depthProbe").hidden=!depths[key];
  if (depths[key]) probe(depths[key]);
}
$("vSet").onchange=()=>visionList("confirm_007");
$("vFilter").onchange=()=>visionList();
$("vId").onchange=vision;
for (const [id,step] of [["vPrev",-1],["vNext",1]]) $(id).onclick=()=>{
  const field=$("vId");
  field.selectedIndex=(field.selectedIndex+step+field.length)%field.length;
  vision();
};

let surfaces=[];
const canvases=all("canvas");
function probe(z) {
  surfaces=z.map((record,i)=>{
    const raw=Uint8Array.from(atob(record),c=>c.charCodeAt(0));
    const buf=new DataView(raw.buffer);
    const values=Array.from({length:19200},(_,n)=>buf.getUint16(n*2,true));
    const img=canvases[i].getContext("2d").createImageData(160,120);
    values.forEach((v,n)=>{
      const t=Math.min(v/2500,2);
      const [left,right,k]=t<=1 ? [[246,218,126],[63,201,182],t] : [[63,201,182],[50,70,125],t-1];
      const c=v ? left.map((a,j)=>Math.round(a*(1-k)+k*right[j])) : [0,0,0];
      img.data.set([...c,255],4*n);
    });
    return {img, values};
  });
  aim();
}
function aim() {
  const x=Number($("u").value), y=Number($("v").value);
  const readout=surfaces.map(({img,values},i)=>{
    const ctx=canvases[i].getContext("2d");
    ctx.putImageData(img,0,0);
    ctx.lineWidth=2;ctx.strokeStyle="#021521";ctx.strokeRect(x-4,y-4,9,9);
    ctx.lineWidth=1;ctx.strokeStyle="#fff";ctx.strokeRect(x-3.5,y-3.5,8,8);
    return values[160*y+x] ? values[160*y+x]+" mm" : "无效";
  });
  $("zText").textContent=`原像素 (${4*x+2}, ${4*y+2})　实测 ${readout[0]}　网格 ${readout[1]}　高斯 ${readout[2]}`;
}
canvases.forEach(c=>c.onclick=e=>{
  const b=c.getBoundingClientRect();
  $("u").value=Math.floor(160*(e.clientX-b.left)/b.width);
  $("v").value=Math.floor(120*(e.clientY-b.top)/b.height);
  aim();
});
$("u").oninput=$("v").oninput=aim;
visionList("confirm_007");

const keyPath=()=>$("pScene").value+"_"+$("pSplit").value;
const terms={PASS:"通过",BLOCKED:"受阻",UNKNOWN:"未知",ADMITTED:"圆柱检查通过",
  REJECTED_BLOCKED:"圆柱与碰撞面相交，拒放",REJECTED_UNKNOWN:"支撑或边界未知，拒放",
  NO_PATH_REPORTED:"未报告路径",ENDPOINT_BLOCKED:"端点受阻",ENDPOINT_UNKNOWN:"端点未知",
  PATH_FOUND:"找到路径",DISCONNECTED:"不连通"};
function tag(v) {
  if (!v) return "—";
  const style=({PASS:"pass",BLOCKED:"fail"})[v]||"unknown";
  return `<b class="${style}">${terms[v]||v}</b>`;
}
function pathList(prefer) {
  const key=keyPath(), q=paths[key], which=$("pFilter").value;
  const offered=q.filter(r=>r.decision!=="NO_PATH_REPORTED");
  const held=offered.filter(r=>r.decision!=="ADMITTED");
  const list=({path:offered,held,unknown:q.filter(r=>r.grid_body_status==="UNKNOWN")})[which]||q;
  setOptions($("pId"),list.map(r=>r.id),prefer||$("pId").value);
  $("pGroup").textContent=`全组 ${q.length} 段，D 提案 ${offered.length} 条，基本足迹准入 ${offered.length-held.length} 条。筛选后 ${list.length} 段。`;
  $("pCsv").href="../physical/"+key+"_paths.csv";
  $("pDetail").hidden=!list.length;
  if (list.length) pathView();
}
function drawPath(r) {
  const [s,e]=r.segment, points=[...r.segment,...r.grid,...r.D];
  const axis=i=>points.map(p=>p[i]), range=a=>Math.max(...a)-Math.min(...a);
  const xs=axis(0),ys=axis(1);
  const scale=Math.min(370/(range(xs)+.30),265/(range(ys)+.30));
  const xy=([x,y])=>[210+(x-(Math.min(...xs)+Math.max(...xs))/2)*scale,
                     150-(y-(Math.min(...ys)+Math.max(...ys))/2)*scale];
  const line=(pts,width,color,extra="")=>pts.length ?
    `<polyline points="${pts.map(p=>xy(p).join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" ${extra}/>` : "";
  let svg=`<defs><pattern id="unit" width="${scale/20}" height="${scale/20}" patternUnits="userSpaceOnUse"><path d="M0 0 H${scale/20} M0 0 V${scale/20}" stroke="#38516b" stroke-width=".9"/></pattern></defs>
    <rect width="420" height="320" fill="url(#unit)"/>
    <path d="M24 294h${scale/10}" stroke="#b2cfe8" stroke-width="3"/><text x="24" y="311" fill="#b2cfe8" font-size="12">10 cm</text>`;
  svg+=line([s,e],scale*.268,"#415268",'opacity=".6"');
  svg+=line(r.grid,7,"#53dec6");
  svg+=line(r.D.length?[s,...r.D,e]:[],4,"#aa92fa");
  svg+=line([s,e],1.6,"white",'stroke-dasharray="5 6"');
  for(const [point,label] of [[s,"起"],[e,"终"]]){
    const [x,y]=xy(point);
    svg+=`<circle cx="${x}" cy="${y}" r="${scale*.134}" fill="none" stroke="#95abbf" stroke-dasharray="3 4"/>
    <circle cx="${x}" cy="${y}" r="13" fill="#e0edf3"/>
    <text x="${x}" y="${y+5}" text-anchor="middle" font-weight="650" font-size="14" fill="#13212d">${label}</text>`;
  }
  $("map").innerHTML=svg;
}
const cases={
  "fr3_dev s4-13":"D 返回直线。原车体沿 +X 有约 49.5 mm 静态间隙，只有额外假设到点转回 −53.13° 才出现左轮相交。这个转向没有被 D 请求。",
  "fr3_dev s4-04":"有向车体沿投影路径平地扫掠时，面 84379 上的见证点在底盘盒内约 14.91 mm。原守卫在启动前拒绝，没有动态碰撞试验。",
  "fr3_dev s2-05":"圆形范围内支撑不完整。有向车体检查显示轮胎、尾球以及实际车形投影有支撑。原守卫仍未放行。",
  "icl_dev s2-08":"参考面距直线中心约 89.25 mm。圆形足迹侵入约 44.75 mm。栅格和 D 都能找到绕路，直段依旧受阻。",
  "fr1_dev s1-05":"D 的直段有基本足迹空间。再加 120.71 mm 安全余量会受阻。两项检查使用不同门限。"
};
function pathView() {
  const key=keyPath(), r=paths[key].find(t=>t.id===$("pId").value);
  $("pTitle").textContent=r.id+"　·　端点俯视图";
  $("endpoints").textContent=r.segment.map(p=>"("+p.map(x=>x.toFixed(3)).join(", ")+")").join(" → ")+" m";
  drawPath(r);
  $("straight").innerHTML=[["grid","通行图"],["usd","实载 USD"],["gt","独立 OBJ"]].map(([b,n])=>{
    const dist=r[b+"_body_nearest_obstacle_distance_lower_m"];
    if (b==="gt" && !key.startsWith("icl")) return '<tr><td>独立参考</td><td colspan="3">本房间无独立参考</td></tr>';
    return `<tr><td>${n}</td><td>${tag(r[b+"_body_status"])}</td><td>${tag(r[b+"_with_margin_status"])}</td><td>${dist ? fmt(dist,2,1000)+" mm" : "—"}</td></tr>`;
  }).join("");
  const grid=r.grid.length ? `网格路径 ${fmt(r.grid_path_length_m,4)} m，USD 圆柱检查${tag(r.grid_path_usd_body)}` : "网格"+(terms[r.grid_connectivity]||r.grid_connectivity);
  const d=r.D.length ? `D 接回端点后 ${fmt(r.D_path_length_anchored_xy_m,4)} m，USD 圆柱${tag(r.D_body_anchor_sweep_usd)}，加余量${tag(r.D_margin_anchor_sweep_usd)}`+
    (key.startsWith("icl") ? `。OBJ 圆柱${tag(r.D_body_anchor_sweep_gt)}，加余量${tag(r.D_margin_anchor_sweep_gt)}` : "") : "D 未报告原端点路径";
  $("routes").innerHTML=grid+"。<br>"+d+"。";
  $("decision").textContent="D 提案处理　"+terms[r.decision]+"。";
  $("example").textContent=cases[key+" "+r.id] || `通行图上，指定直段的基本足迹扫过 ${r.unknown} 个未知格。静态检查没有执行轮驱。`;
}
for (const id of ["pScene","pSplit","pFilter"]) $(id).onchange=()=>pathList();
$("pId").onchange=pathView;
all("[data-case]").forEach(b=>b.onclick=()=>{
  const [scene,id]=b.dataset.case.split(" ");
  $("pScene").value=scene; $("pSplit").value="dev"; $("pFilter").value="all";
  pathList(id);
});
pathList("s4-13");
