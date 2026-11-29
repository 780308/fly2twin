'use strict';

const data = window.fly2twinProgress;
const app = document.querySelector('#app');
const byId = id => document.getElementById(id);
const escape = value => String(value ?? '').replace(/[&<>"']/g, mark => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[mark]);
const fmt = value => new Intl.NumberFormat('zh-CN').format(value);
const missing = message => '<div class="placeholder">' + escape(message) + '</div>';
const url = value => escape(value);
const labels = {train: '训练', eval: '固定评价', test: '固定评价', val: '评价', holdout: '留出'};
const representation = {off: '关闭回访约束', on: '开启回访约束'};

function image(path, alt, lazy = false) {
  return path ? '<img src="' + url(path) + '" alt="' + escape(alt) + '"' + (lazy ? ' loading="lazy"' : '') + '>'
    : missing('待产物');
}

function link(href, text, classes = 'textlink') {
  return '<a class="' + classes + '" href="' + url(href) + '">' + escape(text) + '</a>';
}

function shell(content) {
  app.innerHTML = `
    <header><nav>
      <a class="brand" href="${url(data.home || './index.html')}"><span class="mark" aria-hidden="true">+</span>Fly2Twin</a>
      <div class="nav-detail"><span class="mono">${escape(data.run)}</span><time datetime="${escape(data.built)}">${escape(data.built.replace('T', ' ').slice(0, 16))} CST</time></div>
    </nav></header>
    <main>${content}<footer>Fly2Twin · 本轮工作区产物</footer></main>`;
}

function videoSection(source, title) {
  return `<section class="section" id="video"><div class="section-head"><h2>${escape(title)}</h2>
    ${source ? link(source, '打开 MP4') : ''}</div>
    ${source ? '<video controls playsinline preload="metadata" src="' + url(source) + '"></video>' : missing('待当前阶段素材生成。')}</section>`;
}

function home() {
  const cards = data.scenes.map(scene => {
    const split = Object.entries(scene.counts).map(([key, value]) => `${labels[key] || key} ${fmt(value)}`).join(' · ');
    const summary = split || '待输入清单';
    return `<a href="${url(scene.url)}" class="scene-card">
      <div class="cover">${scene.poster ? image(scene.poster, scene.name + '本轮输入照片') : missing('待输入照片')}</div>
      <div class="scene-content"><div class="scene-line"><h2>${escape(scene.name)}</h2><span class="arrow" aria-hidden="true">↗</span></div>
      <p class="muted">${escape(summary)}</p>
      <div class="status-line">${scene.stages.map(s => `<span class="${s.ready ? 'ready' : ''}">${escape(s.name)} · ${escape(s.ready ? s.value : '待产物')}</span>`).join('')}</div>
      </div></a>`;
  }).join('');
  shell(`
    <div class="hero"><div><h1>场景重建进度</h1><p>打开场景，沿固定相机查看照片、深度、点云与渲染。</p></div>
      ${data.video ? link('#video', '观看合成视频', 'button primary') : ''}</div>
    ${(data.comparisons || []).length ? `<nav class="hero" aria-label="本轮对照">
      <div><h2>本轮对照</h2>${data.comparisons.map(item => link(item.url, item.name, 'button')).join(' ')}</div></nav>` : ''}
    <div class="cards">${cards}</div>
    ${videoSection(data.video, '两场景进度视频')}`);
}

function linkedRecords(records) {
  return Object.entries(records).map(([category, rows]) => `<details class="records panel"><summary>${escape(category)} · ${rows.length} 条记录</summary>
    <ul>${rows.map(row => `<li>${link(row.url, row.name)}</li>`).join('')}</ul></details>`).join('');
}

function scene() {
  const video = data.video;
  const geometry = data.geometry;
  const viewerHref = location.protocol === 'file:' ? 'http://127.0.0.1:8765' + data.viewer_path : data.viewer_path;
  const split = Object.entries(data.counts).map(([key, value]) => `${labels[key] || key} ${fmt(value)} 帧`).join(' · ');
  const latest = data.evaluation.count ? `已有 ${data.evaluation.count} 个固定评价视角` : '本轮固定视角审查';
  const reviews = data.reviews || {};
  shell(`
    <div class="hero"><div><h1>${escape(data.name)}</h1><p>${escape(split || latest)}</p>
      <div class="sections">${[['photos','照片与深度'],['geometry','几何与回访'],['evaluation','固定视角评价'],['export','场景文件'],['video','视频']]
      .map(([id, label]) => link('#' + id, label, '')).join('')}</div></div>
      ${data.export ? link(viewerHref, '打开高斯查看器 ↗', 'button primary') : ''}</div>
    <div class="stages" aria-label="阶段进度">${data.stages.map(s => `<article class="stage" title="${escape(s.detail)}"><h3>${escape(s.name)}</h3>
      <strong class="${s.ready ? 'ready' : ''}">${escape(s.ready ? s.value : '待产物')}</strong></article>`).join('')}</div>

    <section class="section" id="photos"><div class="section-head"><h2>照片与深度</h2>${data.depth_count ? '<span class="muted">' + fmt(data.depth_count) + ' 帧有深度</span>' : ''}</div>
      ${data.frames.length ? `<div class="frame-nav">
        <label for="split">划分</label><select id="split"></select>
        <button id="prev-frame" type="button" aria-label="上一帧">←</button>
        <label for="frame">帧</label><select id="frame"></select>
        <button id="next-frame" type="button" aria-label="下一帧">→</button><output id="frame-spec" for="frame"></output>
      </div><div class="compare"><figure><div id="source-rgb"></div><figcaption>本轮输入照片</figcaption></figure>
        <figure><div id="source-depth"></div><figcaption><span>相机深度预览</span><span>近 · 暖色　　远 · 冷色</span></figcaption></figure></div>` : missing('等待本轮输入清单。')}
      ${data.depth_source ? `<p class="section-note">${escape(data.depth_source)}</p>` : ''}
      ${reviews.input ? `<p class="section-note">${link(reviews.input, '查看轨迹、照片与深度审查图')}</p>` : ''}</section>

    <section class="section" id="geometry"><div class="section-head"><h2>几何与回访</h2>
      ${reviews.geometry ? link(reviews.geometry, '打开固定相机几何审查图') : ''}</div>
      ${geometry ? `<p class="section-note">拖动旋转，滚轮缩放。两侧共享同一视角，亦可投影到上面选中的相机。</p>
      <div class="toolbar">
        <button type="button" id="orbit-view" aria-pressed="true">轨迹与点云</button>
        <button type="button" id="camera-view" aria-pressed="false">当前帧相机</button>
        <button type="button" id="reset-orbit">重置视角</button>
        <button type="button" id="point-play">播放点云展开</button>
        <label for="growth">显示采样比例</label><input id="growth" type="range" min="0" max="100" value="100"><output id="growth-value" for="growth">100%</output>
      </div>
      <div class="compare">${['off','on'].map(mode => `<figure>
        ${geometry.variants[mode] ? '<canvas class="canvas" tabindex="0" id="point-' + mode + '" aria-label="' + representation[mode] + '点云"></canvas>' : missing('待该设置的点云。')}
        <figcaption><span>${representation[mode]}</span><span>${geometry.variants[mode] ? fmt(geometry.variants[mode].total) + ' 点 / 显示 ' + fmt(geometry.variants[mode].sample) : ''}</span></figcaption>
      </figure>`).join('')}</div><p class="section-note" id="point-caption">绿色折线为训练相机轨迹，橙色标记为当前相机。</p>`
      : missing('等待本轮融合点云。')}
      ${data.growth?.length ? `<div class="toolbar"><label for="window-density">本轮融合记录</label>
        <input id="window-density" type="range" min="0" max="${data.growth.length - 1}" value="${data.growth.length - 1}">
        <button type="button" id="window-play">播放点数增长</button><output id="window-value"></output></div>
        <figure id="window-preview"><canvas class="canvas" id="window-cloud" aria-label="本轮累计窗口点云缩略图"></canvas><figcaption>固定轨迹观察视角 · 关闭回访约束 · 支持检查使用全部冻结窗口</figcaption></figure>` : ''}
      ${data.training?.length ? `<p class="section-note">训练记录 · ${data.training.length} 个采样时刻</p><figure><canvas class="canvas" id="training-curve" aria-label="训练过程高斯数量曲线"></canvas><figcaption>记录步数与高斯数</figcaption></figure>` : ''}
    </section>

    <section class="section" id="evaluation"><div class="section-head"><h2>固定视角评价</h2>
      ${data.metrics_csv ? link(data.metrics_csv, '下载逐帧 CSV') : ''}</div>
      ${data.evaluation.count ? `<p class="section-note">评价视角 ${fmt(data.evaluation.count)} 帧，配对图 ${fmt(data.evaluation.paired_count)} 帧。
        ${Object.entries(data.evaluation.averages).map(([key, value]) => `${key.toUpperCase()} 均值 ${value.toFixed(key === 'psnr' ? 2 : 3)}${key === 'psnr' ? ' dB' : ''}`).join(' · ')}</p>
      <div class="toolbar evaluation-bar"><label for="eval-frame">固定相机</label><select id="eval-frame"></select>
        <button type="button" id="worst-frame">跳到最低 PSNR</button><button type="button" id="inspect-eval-frame">在几何中查看</button><output id="eval-score"></output></div>
        <figure class="wide"><div id="eval-pair"></div><figcaption>原图 · 本轮固定相机渲染 · 像素误差</figcaption></figure>
        ${data.diagnosis ? `<p class="section-note">支持诊断 · 训练帧 992 的 PSNR 为 ${data.diagnosis.train.psnr.toFixed(2)} dB，
          有效像素中不透明度大于 0.5 的占比是 ${(100 * data.diagnosis.train.alpha_above_half).toFixed(2)}%。
          固定评价帧 1051 对应 ${data.diagnosis.test.psnr.toFixed(2)} dB 和 ${(100 * data.diagnosis.test.alpha_above_half).toFixed(2)}%，建筑与右侧路面可见缺失。优先补后段有深度的视角。</p>` : ''}`
      : missing('等待本轮固定相机渲染与逐帧指标。')}</section>

    <section class="section" id="export"><div class="section-head"><h2>场景文件</h2></div>
      ${data.export ? `<div class="panel panel-pad"><p>完整 SH${escape(data.export.sh_degree)} 高斯与融合点云</p><p class="section-note">以采集相机姿态开场。WASD 移动，鼠标拖动转向，V 切换高斯与点云，G 切换引导模式。</p>
        <div class="toolbar">${link(viewerHref, '原生查看器 ↗', 'button primary')}${link('../export/' + data.export.manifest, 'scene.json', 'button')}
          ${link('../export/' + data.export.model, '完整高斯 PLY', 'button')}${link('../export/' + data.export.point_cloud, '点云 PLY', 'button')}</div></div>` : missing('等待完整高斯和点云导出。')}
      ${linkedRecords(data.records)}</section>
    ${videoSection(video, '场景进度视频')}`);

  let selected = data.frames[0];
  let redraw = () => {};
  let selectFrame = () => {};
  if (data.frames.length) {
    const splitSelect = byId('split');
    const frameSelect = byId('frame');
    const splitNames = ['all', ...Object.keys(data.counts)];
    splitSelect.replaceChildren(...splitNames.map(split => new Option(labels[split] || (split === 'all' ? '全部' : split), split)));
    function showFrame() {
      selected = data.frames.find(frame => frame.id === frameSelect.value);
      if (!selected) return;
      byId('source-rgb').innerHTML = image(selected.image, selected.name || selected.id);
      byId('source-depth').innerHTML = selected.depth ? image(selected.depth, selected.id + ' 深度')
        : missing('该帧没有可查看的融合深度。');
      byId('frame-spec').textContent = [labels[selected.split] || selected.split, selected.width && selected.height ? selected.width + '×' + selected.height : '',
        selected.K ? 'fx ' + selected.K[0][0].toFixed(1) + ' / fy ' + selected.K[1][1].toFixed(1) : ''].filter(Boolean).join(' · ');
      redraw();
    }
    function showSplit() {
      const filter = data.frames.filter(frame => splitSelect.value === 'all' || splitSelect.value === frame.split);
      frameSelect.replaceChildren(...filter.map(frame => new Option(frame.id + ' · ' + (frame.name || ''), frame.id)));
      showFrame();
    }
    splitSelect.addEventListener('change', showSplit);
    frameSelect.addEventListener('change', showFrame);
    function moveFrame(delta) {
      frameSelect.selectedIndex = Math.max(0, Math.min(frameSelect.length - 1, frameSelect.selectedIndex + delta));
      showFrame();
    }
    selectFrame = id => {
      splitSelect.value = 'all';
      showSplit();
      frameSelect.value = id;
      showFrame();
    };
    byId('prev-frame').onclick = () => moveFrame(-1);
    byId('next-frame').onclick = () => moveFrame(1);
    showSplit();
  }
  if (geometry) redraw = pointViewer(geometry, data.frames, () => selected);
  if (data.growth?.length) showGrowth(data.growth);
  if (data.training?.length) showTraining(data.training);
  if (data.evaluation.count) {
    const evaluated = data.frames.filter(frame => Object.keys(frame.scores).length);
    const menu = byId('eval-frame');
    const worst = data.evaluation.worst_ids[0];
    menu.replaceChildren(...evaluated.map(frame => new Option(frame.id + ' · ' + (frame.name || ''), frame.id)));
    function showEvaluation() {
      const frame = evaluated.find(candidate => candidate.id === menu.value);
      if (!frame) return;
      byId('eval-pair').innerHTML = image(frame.pair, frame.id + ' 固定视角对照');
      byId('eval-score').textContent = Object.entries(frame.scores)
        .map(([key, value]) => key.toUpperCase() + ' ' + value.toFixed(key === 'psnr' ? 2 : 3) + (key === 'psnr' ? ' dB' : '')).join(' · ');
    }
    if (worst) menu.value = worst;
    byId('worst-frame').disabled = !worst;
    menu.addEventListener('change', showEvaluation);
    byId('worst-frame').onclick = () => { menu.value = worst; showEvaluation(); };
    byId('inspect-eval-frame').disabled = !geometry;
    byId('inspect-eval-frame').onclick = () => {
      selectFrame(menu.value);
      byId('camera-view').click();
      byId('geometry').scrollIntoView();
    };
    showEvaluation();
  }
}

function normPosition(matrix, cloud) {
  if (!matrix || matrix.length < 3) return null;
  return cloud.center.map((value, axis) => (matrix[axis][3] - value) / cloud.radius);
}

function pointViewer(cloud, views, current) {
  const variants = Object.fromEntries(Object.entries(cloud.variants).map(([key, value]) => {
    const canvas = byId('point-' + key);
    const payload = Uint8Array.from(atob(value.payload), char => char.charCodeAt(0));
    return [key, {canvas, ctx: canvas.getContext('2d', {alpha:false}), points: new Float32Array(payload.buffer)}];
  }));
  const initial = {yaw: .47, pitch: -.28, zoom: 1.0};
  const position = {...initial};
  const slider = byId('growth');
  const route = views.filter(frame => frame.split === 'train').map(frame => normPosition(frame.c2w, cloud)).filter(Boolean);
  let mode = 'orbit';
  let playing = false;
  let queued = false;

  function projectOrbit(w, h) {
    const cy = Math.cos(position.yaw), sy = Math.sin(position.yaw);
    const cp = Math.cos(position.pitch), sp = Math.sin(position.pitch);
    const scale = Math.min(w, h) * .48 * position.zoom;
    return (x, y, z) => {
      const horizontal = cy * x + sy * z;
      const other = -sy * x + cy * z;
      return [w * .5 + scale * horizontal, h * .5 - scale * (cp * y - sp * other), sp * y + cp * other];
    };
  }

  function projectCamera(w, h, frame) {
    if (!frame?.c2w || !frame?.K || !frame.width || !frame.height) return null;
    const origin = normPosition(frame.c2w, cloud);
    const R = frame.c2w;
    const K = frame.K;
    const scale = Math.min(w / frame.width, h / frame.height);
    const xShift = (w - frame.width * scale) / 2;
    const yShift = (h - frame.height * scale) / 2;
    return (x, y, z) => {
      const ox = x - origin[0], oy = y - origin[1], oz = z - origin[2];
      const X = R[0][0] * ox + R[1][0] * oy + R[2][0] * oz;
      const Y = R[0][1] * ox + R[1][1] * oy + R[2][1] * oz;
      const Z = R[0][2] * ox + R[1][2] * oy + R[2][2] * oz;
      if (Z < 0.005) return null;
      const u = (K[0][0] * X + K[0][1] * Y) / Z + K[0][2];
      const v = (K[1][0] * X + K[1][1] * Y) / Z + K[1][2];
      if (u < 0 || v < 0 || u >= frame.width || v >= frame.height) return null;
      return [u * scale + xShift, v * scale + yShift, -Z];
    };
  }

  function render() {
    queued = false;
    const frame = current();
    const viewText = mode === 'camera' ? (frame?.name || frame?.id || '') : '';
    byId('point-caption').textContent = mode === 'camera' ?
      '已应用所选相机的位姿和内参 · ' + viewText :
      '绿色折线为训练相机轨迹，橙色标记为当前相机。';
    byId('growth-value').textContent = slider.value + '%';
    for (const {canvas, ctx, points} of Object.values(variants)) {
      const width = Math.max(1, Math.round(canvas.clientWidth));
      const height = Math.max(1, Math.round(canvas.clientHeight));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      ctx.fillStyle = '#101813';
      ctx.fillRect(0, 0, width, height);
      const projected = mode === 'camera' ? projectCamera(width, height, frame) : projectOrbit(width, height);
      if (!projected) continue;
      const count = Math.round(points.length / 6 * Number(slider.value) / 100);
      const layers = Array.from({length: 14}, () => []);
      for (let i = 0; i < count * 6; i += 6) {
        const pt = projected(points[i], points[i + 1], points[i + 2]);
        if (!pt || pt[0] < 0 || pt[1] < 0 || pt[0] >= width || pt[1] >= height) continue;
        const slice = Math.max(0, Math.min(13, Math.floor((pt[2] + 1.6) * 4)));
        layers[slice].push(pt[0], pt[1], i);
      }
      for (const layer of layers) {
        for (let n = 0; n < layer.length; n += 3) {
          const i = layer[n + 2];
          ctx.fillStyle = 'rgb(' + [points[i + 3], points[i + 4], points[i + 5]].join(',') + ')';
          ctx.fillRect(Math.round(layer[n]), Math.round(layer[n + 1]), 2, 2);
        }
      }
      if (mode === 'orbit' && route.length) {
        ctx.strokeStyle = '#bcea86';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        route.map(x => projected(...x)).forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
        ctx.stroke();
        const active = normPosition(frame?.c2w, cloud);
        if (active) {
          const [x, y] = projected(...active);
          ctx.fillStyle = '#f0bd79';
          ctx.fillRect(x - 3, y - 3, 6, 6);
        }
      }
    }
  }

  function redraw() {
    if (!queued) {
      queued = true;
      requestAnimationFrame(render);
    }
  }

  function setMode(next) {
    mode = next;
    byId('orbit-view').setAttribute('aria-pressed', next === 'orbit');
    byId('camera-view').setAttribute('aria-pressed', next === 'camera');
    redraw();
  }

  const reset = () => { Object.assign(position, initial); setMode('orbit'); };
  byId('reset-orbit').onclick = reset;
  byId('orbit-view').onclick = () => setMode('orbit');
  byId('camera-view').onclick = () => setMode('camera');
  slider.addEventListener('input', () => { playing = false; redraw(); });
  byId('point-play').onclick = () => {
    const start = performance.now();
    playing = true;
    function tick(now) {
      if (!playing) return;
      slider.value = Math.min(100, (now - start) / 28);
      redraw();
      if (Number(slider.value) < 100) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  };

  for (const {canvas} of Object.values(variants)) {
    let drag = null;
    canvas.addEventListener('pointerdown', e => {
      if (mode === 'camera') return;
      canvas.setPointerCapture(e.pointerId);
      drag = [e.clientX, e.clientY];
    });
    canvas.addEventListener('pointermove', e => {
      if (!drag) return;
      position.yaw += (e.clientX - drag[0]) * .008;
      position.pitch = Math.max(-1.55, Math.min(1.55, position.pitch + (e.clientY - drag[1]) * .008));
      drag = [e.clientX, e.clientY];
      redraw();
    });
    canvas.addEventListener('lostpointercapture', () => { drag = null; });
    canvas.addEventListener('wheel', e => {
      if (mode === 'camera') return;
      e.preventDefault();
      position.zoom = Math.max(.25, Math.min(8, position.zoom * Math.exp(-e.deltaY / 800)));
      redraw();
    }, {passive: false});
    canvas.addEventListener('keydown', event => {
      const turns = {ArrowLeft: [-.1, 0], ArrowRight:[.1, 0], ArrowUp:[0,-.1], ArrowDown:[0,.1]};
      if (mode !== 'orbit' || !turns[event.key]) return;
      event.preventDefault();
      const [yaw, pitch] = turns[event.key];
      position.yaw += yaw;
      position.pitch = Math.max(-1.55, Math.min(1.55, position.pitch + pitch));
      redraw();
    });
    new ResizeObserver(redraw).observe(canvas);
  }
  redraw();
  return redraw;
}

function showGrowth(rows) {
  const canvas = byId('window-cloud');
  const context = canvas.getContext('2d', {alpha:false});
  const clouds = rows.map(row => row.cloud ? new Float32Array(Uint8Array.from(
    atob(row.cloud.payload), char => char.charCodeAt(0)).buffer) : null);
  const angle = .45, tilt = -.30;
  const cos = Math.cos(angle), sin = Math.sin(angle), ct = Math.cos(tilt), st = Math.sin(tilt);
  const slider = byId('window-density');
  let timer;
  function describe() {
    const row = rows[Number(slider.value)];
    byId('window-value').textContent = row.label + ' · ' +
      Object.entries(row.points).map(([mode, value]) => mode.toUpperCase() + ' ' + fmt(value) + ' 点').join(' / ');
    const points = clouds[Number(slider.value)];
    byId('window-preview').hidden = !points;
    if (!points) return;
    const w = canvas.width = canvas.clientWidth;
    const h = canvas.height = Math.min(370, canvas.clientHeight);
    const scale = Math.min(w, h) * .48;
    context.fillStyle = '#101813';
    context.fillRect(0, 0, w, h);
    for (let i = 0; i < points.length; i += 6) {
      const x = points[i], y = points[i + 1], z = points[i + 2];
      const horizontal = cos * x + sin * z;
      const other = -sin * x + cos * z;
      const px = w/2 + scale * horizontal, py = h/2 - scale * (ct * y - st * other);
      context.fillStyle = 'rgb(' + [points[i + 3], points[i + 4], points[i + 5]].join(',') + ')';
      context.fillRect(px, py, 2, 2);
    }
  }
  slider.addEventListener('input', () => { clearInterval(timer); describe(); });
  byId('window-play').onclick = () => {
    clearInterval(timer);
    slider.value = 0;
    describe();
    timer = setInterval(() => {
      slider.value = Number(slider.value) + 1;
      describe();
      if (Number(slider.value) >= Number(slider.max)) clearInterval(timer);
    }, 750);
  };
  new ResizeObserver(describe).observe(canvas);
  describe();
}

function showTraining(rows) {
  const canvas = byId('training-curve');
  const ctx = canvas.getContext('2d');
  new ResizeObserver(() => {
    const width = canvas.width = canvas.clientWidth;
    const height = canvas.height = Math.min(255, canvas.clientHeight);
    const low = Math.min(...rows.map(row => row.count));
    const high = Math.max(...rows.map(row => row.count));
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = '#bcea86';
    ctx.fillStyle = '#d8edca';
    ctx.font = '12px monospace';
    const locations = rows.map((row, index) => [28 + (width - 68) * index / Math.max(rows.length - 1, 1),
      height - 37 - (height - 64) * (row.count - low) / Math.max(high - low, 1)]);
    ctx.beginPath();
    locations.forEach(([x, y], index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.stroke();
    locations.forEach(([x, y], index) => {
      ctx.fillRect(x - 2, y - 2, 4, 4);
      if (!index || index === rows.length - 1) {
        ctx.fillText(fmt(rows[index].count), Math.max(0, x - 23), y - 10);
        ctx.fillText(fmt(rows[index].step), Math.max(0, x - 13), height - 13);
      }
    });
  }).observe(canvas);
}

if (data.type === 'home') home();
else scene();
