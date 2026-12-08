import * as T from 'three';
import {PLYLoader} from './viewer/vendor/three/examples/jsm/loaders/PLYLoader.js';
import {OrbitControls} from './orbit.js';
const result=document.getElementById('result'),view=document.getElementById('viewport');
async function main(){
  const run=new URLSearchParams(location.search).get('run');
  if(!run || !/^[a-zA-Z0-9-]+$/.test(run)) throw Error('无效的运行名称');
  const dir='./';
  document.getElementById('obj').href='https://fly2twin-windsor-assets.buzzy-stoat-0775.chatgpt.site/assets/collision.obj';document.getElementById('stats').href=dir+'asset.json';
  const [geo,sceneData,report]=await Promise.all([new PLYLoader().loadAsync('https://fly2twin-windsor-assets.buzzy-stoat-0775.chatgpt.site/assets/surface.ply'),
    fetch('./scene-web.json').then(r=>r.json()),fetch(dir+'asset.json').then(r=>r.json())]);
  const renderer=new T.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));
  view.append(renderer.domElement);const scene=new T.Scene();scene.background=new T.Color(0x263134);
  const material=new T.MeshBasicMaterial({vertexColors:!!geo.attributes.color,side:T.DoubleSide,color:geo.attributes.color?0xffffff:0xd1d1cb});
  const mesh=new T.Mesh(geo,material);scene.add(mesh);
  const camera=new T.PerspectiveCamera(52,1,.01,1000);camera.up.fromArray(sceneData.world_up);
  const controls=new OrbitControls(camera,renderer.domElement);
  const marker=new T.Mesh(new T.SphereGeometry(.021,12,10),new T.MeshBasicMaterial({color:0xff4713}));
  marker.visible=false;scene.add(marker);
  const draw=()=>renderer.render(scene,camera);controls.addEventListener('change',draw);
  const resize=()=>{renderer.setSize(view.clientWidth,view.clientHeight,false);camera.aspect=view.clientWidth/view.clientHeight;camera.updateProjectionMatrix();draw();};
  const frames=sceneData.capture_corridor;const mid=frames.training_frame_ids[Math.floor(frames.training_frame_ids.length/2)];
  const j=frames.frame_ids.indexOf(mid);
  function reset(){
    camera.position.fromArray(frames.centers[j]);const axis=new T.Vector3().fromArray(frames.forward_axes[j]);
    controls.target.copy(camera.position).addScaledVector(axis,2);
    marker.visible=false;controls.update();resize();
  }
  reset();new ResizeObserver(resize).observe(view);
  const demo={triangles:geo.index?geo.index.count/3:geo.attributes.position.count/3,queries:0,lastHit:null};
  if(demo.triangles!==report.reloaded_collision.triangles) throw Error('展示网格与碰撞几何的面数不一致');
  result.textContent=demo.triangles.toLocaleString()+' 个三角面，已打开采集机位 '+mid+'。';
  const wire=document.getElementById('wire');wire.onclick=()=>{material.wireframe=!material.wireframe;wire.setAttribute('aria-pressed',String(material.wireframe));draw();};
  document.getElementById('reset').onclick=reset;
  const ray=new T.Raycaster(),q=new T.Vector2();let pressed=null;
  renderer.domElement.addEventListener('pointerdown',e=>pressed=[e.clientX,e.clientY]);
  renderer.domElement.addEventListener('pointerup',e=>{
    if(!pressed || Math.hypot(e.clientX-pressed[0],e.clientY-pressed[1])>5)return;
    const box=renderer.domElement.getBoundingClientRect();q.set(2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height);
    ray.setFromCamera(q,camera);const hit=ray.intersectObject(mesh)[0];demo.queries++;
    marker.visible=!!hit;demo.lastHit=hit?hit.point.toArray():null;
    if(hit){marker.position.copy(hit.point);result.textContent='命中点 ('+hit.point.toArray().map(x=>x.toFixed(3)).join(', ')+')，距离 '+hit.distance.toFixed(3)+' 工作单位。';}
    else result.textContent='该射线未命中已重建表面。';
    draw();
  });
  window.truckSurface=demo;
}
main().catch(e=>{result.textContent='表面加载失败。'+e.message;console.error(e);});
