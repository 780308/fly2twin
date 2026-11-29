'use strict';

const byId = (id) => document.getElementById(id);
const { bounds, episodes, dt, columns, areaLegend } = window.round2Replay;
const episode = byId('episode');
const layer = byId('layer');
const play = byId('play');
const step = byId('step');
const stats = byId('stats');
const time = byId('time');
const caption = byId('map-caption');
const canvas = byId('route-map');
const map = canvas.getContext('2d');
const depth = byId('depth-map').getContext('2d');
const names = { success: '到达', collision: '碰撞', timeout: '超时', out_of_bounds: '越界' };
const controls = { positive_control: '空地对照', collision_control: '障碍对照', out_of_bounds_control: '边界对照' };
const layers = {};
let timer = null;
let clockBase = 0;
let startStep = 0;
let atlas;

function xy(position) {
  return [
    (position[0] - bounds[0]) / (bounds[1] - bounds[0]) * canvas.width,
    (bounds[3] - position[1]) / (bounds[3] - bounds[2]) * canvas.height,
  ];
}

function route(positions, color, width, dashed = false) {
  if (!positions.length) return;
  map.beginPath();
  map.setLineDash(dashed ? [6, 5] : []);
  map.moveTo(...xy(positions[0]));
  for (const position of positions.slice(1)) map.lineTo(...xy(position));
  map.strokeStyle = color;
  map.lineWidth = width;
  map.stroke();
  map.setLineDash([]);
}

function marker(position, color, label = '') {
  const [x, y] = xy(position);
  map.fillStyle = color;
  map.strokeStyle = '#122015';
  map.lineWidth = 2;
  map.beginPath();
  map.arc(x, y, 5.5, 0, Math.PI * 2);
  map.stroke();
  map.fill();
  if (label) {
    map.strokeText(label, x + 8, y - 6);
    map.fillText(label, x + 8, y - 6);
  }
}

function draw() {
  const entry = episodes[Number(episode.value)];
  const frame = Number(step.value);
  const background = layers[layer.value];
  map.fillStyle = '#121a16';
  map.fillRect(0, 0, canvas.width, canvas.height);
  if (background?.naturalWidth) map.drawImage(background, 0, 0, canvas.width, canvas.height);
  map.font = 'bold 16px sans-serif';
  route(entry.reference, '#b7cedc', 1.7, true);
  route(entry.p.slice(0, frame + 1), '#ffd37e', 3);
  marker(entry.start, '#97d674', '起');
  marker(entry.goal, '#dc9dff', '终');
  marker(entry.p[frame], entry.collision[frame] ? '#ff654b' : '#fff8db');

  if (atlas?.naturalWidth) {
    depth.drawImage(atlas, frame % columns * 64, Math.floor(frame / columns) * 48, 64, 48, 0, 0, 64, 48);
  }
  const values = [
    ['路线结局', names[entry.result]],
    ['当前位置', entry.p[frame].map((coordinate) => coordinate.toFixed(1)).join(', ')],
    ['距观测点', `${entry.clearance[frame].toFixed(2)} 仿真米`],
    ['距终点', `${entry.distance[frame].toFixed(2)} 仿真米`],
    ['碰撞标记', entry.collision[frame] ? '有' : '无'],
  ];
  stats.replaceChildren(...values.flatMap(([label, value]) => {
    const name = document.createElement('dt');
    const description = document.createElement('dd');
    name.textContent = label;
    description.textContent = value;
    return [name, description];
  }));
  time.value = `${(frame * dt).toFixed(1)} / ${((entry.p.length - 1) * dt).toFixed(1)} 秒`;
  const legend = layer.value === 'area' ? areaLegend : '彩色点为保留的观测几何。';
  caption.textContent = `${legend} 虚线为网格参考路线，黄线为实际轨迹。`;
}

function stop() {
  if (timer !== null) cancelAnimationFrame(timer);
  timer = null;
  play.textContent = '播放';
}

function tick(now) {
  const elapsed = Math.max(0, now - clockBase);
  const frame = Math.min(startStep + Math.floor(elapsed / 1000 / dt), Number(step.max));
  if (frame !== Number(step.value)) {
    step.value = frame;
    draw();
  }
  if (frame === Number(step.max)) stop();
  else timer = requestAnimationFrame(tick);
}

function choose() {
  stop();
  const entry = episodes[Number(episode.value)];
  step.max = entry.p.length - 1;
  step.value = 0;
  depth.clearRect(0, 0, 64, 48);
  atlas = new Image();
  atlas.addEventListener('load', draw);
  atlas.src = `./assets/replay/${entry.atlas}`;
  draw();
}

episodes.forEach((entry, index) => {
  episode.add(new Option(`${controls[entry.kind] ?? `路线 ${index + 1}`} · ${names[entry.result]}`, index));
});

for (const key of ['area', 'cloud']) {
  const image = new Image();
  layers[key] = image;
  image.addEventListener('load', draw);
  image.src = `./assets/replay/${key}.png`;
}

episode.addEventListener('change', choose);
layer.addEventListener('change', draw);
step.addEventListener('input', () => { stop(); draw(); });
play.addEventListener('click', () => {
  if (timer !== null) {
    stop();
    return;
  }
  if (step.value === step.max) {
    step.value = 0;
    draw();
  }
  startStep = Number(step.value);
  clockBase = performance.now();
  play.textContent = '暂停';
  timer = requestAnimationFrame(tick);
});

choose();
