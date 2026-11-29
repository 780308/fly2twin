"use strict";

const data = JSON.parse(document.querySelector("#coverage-data").textContent);
const byId = id => document.getElementById(id);
const units = ["X", "Y", "Z"];
const compareKeys = data.has_alpha ? ["psnr", "ssim", "alpha"] : ["psnr", "ssim"];
const metricInfo = {
  psnr: {title: "PSNR", digits: 2, scale: 1, unit: " dB", deltaUnit: " dB"},
  ssim: {title: "SSIM", digits: 3, scale: 1, unit: "", deltaUnit: ""},
  alpha: {title: "α 覆盖", digits: 1, scale: 100, unit: "%", deltaUnit: " 个百分点"},
};
const count = value => new Intl.NumberFormat("zh-CN").format(value);
const labels = {rgb: "真实 RGB", baseline: "首轮渲染", coverage: "补覆盖重训渲染",
  baseline_error: "首轮像素误差", coverage_error: "重训像素误差"};
const pretty = (key, value) => {
  const {digits, scale, unit} = metricInfo[key];
  return (value * scale).toFixed(digits) + unit;
};
const delta = (key, change) => {
  const {digits, scale, deltaUnit} = metricInfo[key];
  const magnitude = (Math.abs(change) * scale).toFixed(digits);
  const sign = Number(magnitude) ? (change >= 0 ? "+" : "−") : "";
  const color = sign === "+" ? "gain" : sign === "−" ? "loss" : "";
  return `<span class="delta ${color}">${sign}${magnitude}${deltaUnit}</span>`;
};
const initial = data.frames.reduce((worst, frame, index) =>
  frame.scores.baseline.psnr < data.frames[worst].scores.baseline.psnr ? index : worst, 0);
let selected = initial;
let mode = "rgb";

function populate() {
  const host = location.protocol === "file:" ? data.viewer_origin : "";
  byId("native-viewer").href = host + data.coverage.viewer;
  byId("scene-manifest").href = host + data.coverage.manifest;
  byId("overview").textContent = `训练影像 ${data.baseline.train_count} → ${data.coverage.train_count} 帧。使用同一组 ${data.frames.length} 张冻结评价相机比较两轮重建。`;
  byId("summary").innerHTML = compareKeys.map(key => {
    const before = data.baseline.mean[key];
    const after = data.coverage.mean[key];
    return `<article><p>${metricInfo[key].title} 均值</p><strong>${pretty(key, before)} → ${pretty(key, after)}</strong>${delta(key, after - before)}</article>`;
  }).join("");
  byId("frames").innerHTML = data.frames.map((frame, index) =>
    `<button type="button" data-frame="${index}" aria-pressed="false">${frame.id}</button>`).join("");
  const {added, removed, shared, added_depth: addedDepth, axes} = data.route;
  const parts = [`共用 ${shared} 帧`, `新增 ${added} 帧（${addedDepth} 帧有深度）`];
  if (removed) parts.push(`仅首轮 ${removed} 帧`);
  byId("route-counts").textContent = parts.join(" · ");
  byId("legend-removed").hidden = !removed;
  byId("route-axes").textContent = `${units[axes[0]]}–${units[axes[1]]} 投影`;
  const {valid_pixels: valid, eval_pixels: total} = data.frames[0];
  const sameDomainCount = data.frames.every(frame => frame.valid_pixels === valid && frame.eval_pixels === total);
  const pixels = sameDomainCount ? `每张有效像素 ${count(valid)} / ${count(total)}` : "逐帧像素分母见 CSV";
  byId("evaluation-method").textContent = `${data.resolution.join("×")} · ${pixels} · 固定 K / c2w · 逐帧算术平均`;
  byId("alpha-method").hidden = !data.has_alpha;
  for (const key of ["baseline", "coverage"]) {
    const run = data[key];
    byId(key + "-detail").textContent = `${run.id} · ${count(run.steps)} 步 · ${count(run.gaussians)} 个高斯（SH${run.sh_degree}） · ${run.depth_count} 个训练视角有深度`;
  }
  const header = compareKeys.map(key => `<th scope="col">${metricInfo[key].title} 首轮 → 重训</th><th scope="col">变化</th>`).join("");
  byId("scores-table").querySelector("thead").innerHTML = `<tr><th scope="col">帧号</th>${header}</tr>`;
  byId("scores-table").querySelector("tbody").innerHTML = data.frames.map((frame, index) => {
    const cells = compareKeys.map(key => {
      const {baseline, coverage} = frame.scores;
      return `<td>${pretty(key, baseline[key])} → ${pretty(key, coverage[key])}</td><td>${delta(key, coverage[key] - baseline[key])}</td>`;
    }).join("");
    return `<tr><td><button class="frame-link" type="button" data-frame="${index}">${frame.id}</button></td>${cells}</tr>`;
  }).join("");
}

function selectFrame(index, jump = false) {
  selected = index;
  const frame = data.frames[index];
  document.querySelectorAll("#frames button").forEach((button, i) =>
    button.setAttribute("aria-pressed", String(i === index)));
  document.querySelectorAll("#scores-table tbody tr").forEach((row, i) =>
    row.setAttribute("aria-current", String(i === index)));
  byId("frame-caption").textContent = frame.name + (index === initial ? " · 首轮 PSNR 最低" : "");
  byId("frame-scores").innerHTML = compareKeys.slice(0, 2).map(key => {
    const {baseline, coverage} = frame.scores;
    return `${metricInfo[key].title} ${pretty(key, baseline[key])} → ${pretty(key, coverage[key])} (${delta(key, coverage[key] - baseline[key])})`;
  }).join("　");
  showImages();
  drawRoute();
  if (jump) {
    byId("review").scrollIntoView();
    document.querySelector(`#frames [data-frame="${index}"]`).focus({preventScroll: true});
  }
}

function showImages() {
  const frame = data.frames[selected];
  for (const key of ["rgb", "baseline", "coverage"]) {
    const asset = mode === "error" && key !== "rgb" ? key + "_error" : key;
    const image = byId(key);
    image.width = data.resolution[0];
    image.height = data.resolution[1];
    image.alt = `${frame.name} 的${labels[asset]}`;
    image.src = frame.images[asset];
    const link = byId(key + "-link");
    link.href = image.src;
    link.setAttribute("aria-label", `打开原尺寸${labels[asset]}`);
    if (key !== "rgb") byId(key + "-caption").textContent = labels[asset];
  }
  byId("error-key").hidden = mode !== "error";
}

function canvasContext(canvas) {
  const scale = Math.min(devicePixelRatio || 1, 2);
  const box = canvas.getBoundingClientRect();
  canvas.width = Math.round(box.width * scale);
  canvas.height = Math.round(box.height * scale);
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  return {context, width: box.width, height: box.height};
}

const theme = getComputedStyle(document.documentElement);
const colors = Object.fromEntries(Object.entries({shared: "accent", added: "added", removed: "removed", test: "test"})
  .map(([key, property]) => [key, theme.getPropertyValue("--" + property).trim()]));
const routeTargets = new Map();

function drawMark(ctx, point, x, y) {
  const active = data.frames[selected].id === point.id;
  const radius = active ? 6 : point.category === "test" ? 4.5 : point.category === "added" ? 3.5 : 2.6;
  ctx.fillStyle = colors[point.category];
  if (point.category === "test") {
    ctx.beginPath();
    ctx.moveTo(x, y - radius);
    ctx.lineTo(x + radius, y);
    ctx.lineTo(x, y + radius);
    ctx.lineTo(x - radius, y);
    ctx.closePath();
    ctx.fill();
  } else {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  if (active) {
    ctx.strokeStyle = "#e0ecfc";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(x, y, radius + 4, 0, Math.PI * 2);
    ctx.stroke();
  }
}

function drawPlot(canvas, isTimeline) {
  const {context: ctx, width, height} = canvasContext(canvas);
  if (width < 40) return;
  const {points, axes} = data.route;
  const activeId = data.frames[selected].id;
  const xs = points.map(point => point.xyz[axes[0]]);
  const ys = points.map(point => point.xyz[axes[1]]);
  const loX = Math.min(...xs), loY = Math.min(...ys);
  const hiX = Math.max(...xs), hiY = Math.max(...ys);
  const scale = Math.min((width - 48) / Math.max(hiX - loX, 1e-12), (height - 51) / Math.max(hiY - loY, 1e-12));
  const xStart = points[0].id, xEnd = points[points.length - 1].id;
  const yLane = {test: 17, added: 31, shared: 46, removed: 46};
  const plot = isTimeline ? (point => [18 + (width - 36) * (point.id - xStart) / (xEnd - xStart), yLane[point.category]]) :
    (point => [width / 2 + scale * (point.xyz[axes[0]] - (loX + hiX) / 2),
      height / 2 - scale * (point.xyz[axes[1]] - (loY + hiY) / 2)]);
  ctx.strokeStyle = "#2d3c39";
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (isTimeline) {
    for (const y of [17, 31, 46]) { ctx.moveTo(18, y); ctx.lineTo(width - 18, y); }
    ctx.fillStyle = "#b0bdb6";
    ctx.font = "11px monospace";
    ctx.fillText(String(xStart), 18, 69);
    ctx.textAlign = "right";
    ctx.fillText(String(xEnd), width - 18, 69);
    ctx.textAlign = "center";
    ctx.fillText("源帧编号", width / 2, 69);
  } else {
    for (let i = 1; i < 10; i++) { ctx.moveTo(width * i / 10, 9); ctx.lineTo(width * i / 10, height - 8); }
    for (let i = 1; i < 6; i++) { ctx.moveTo(8, height * i / 6); ctx.lineTo(width - 8, height * i / 6); }
  }
  ctx.stroke();
  if (!isTimeline) {
    ctx.strokeStyle = "#627269";
    for (let index = 1; index < points.length; index++) {
      ctx.setLineDash(points[index].id - points[index - 1].id > 1 ? [3, 4] : []);
      ctx.beginPath();
      ctx.moveTo(...plot(points[index - 1]));
      ctx.lineTo(...plot(points[index]));
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  for (const point of points) if (point.category !== "test") drawMark(ctx, point, ...plot(point));
  const tests = points.filter(point => point.category === "test" && point.id !== activeId);
  tests.push(points.find(point => point.id === activeId));
  const targets = tests.map(point => {
    const [x, y] = plot(point);
    drawMark(ctx, point, x, y);
    if (point.id === activeId && !isTimeline) {
      ctx.font = "12px monospace";
      ctx.textAlign = x > width - 45 ? "right" : "left";
      ctx.fillStyle = "#e0ecfc";
      ctx.fillText(String(point.id), x + (x > width - 45 ? -12 : 12), y + 4);
    }
    return {x, y, id: point.id};
  });
  routeTargets.set(canvas, targets);
}

function drawRoute() {
  drawPlot(byId("trajectory"), false);
  drawPlot(byId("timeline"), true);
}

function findTarget(event) {
  const canvas = event.currentTarget;
  const box = canvas.getBoundingClientRect();
  const x = event.clientX - box.left, y = event.clientY - box.top;
  const targets = routeTargets.get(canvas) || [];
  return targets.reduce((best, point) => {
    const distance = Math.hypot(point.x - x, point.y - y);
    return distance < best.distance ? {id: point.id, distance} : best;
  }, {distance: 12});
}

populate();
selectFrame(initial);
byId("frames").addEventListener("click", event => {
  const button = event.target.closest("button[data-frame]");
  if (button) selectFrame(Number(button.dataset.frame));
});
byId("frames").addEventListener("keydown", event => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  const step = event.key === "ArrowRight" ? 1 : -1;
  const index = (selected + step + data.frames.length) % data.frames.length;
  selectFrame(index);
  document.querySelector(`#frames [data-frame="${index}"]`).focus();
});
byId("modes").addEventListener("click", event => {
  const button = event.target.closest("button[data-mode]");
  if (!button) return;
  mode = button.dataset.mode;
  document.querySelectorAll("#modes button").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
  showImages();
});
byId("scores-table").addEventListener("click", event => {
  const button = event.target.closest("button[data-frame]");
  if (button) selectFrame(Number(button.dataset.frame), true);
});
for (const canvas of [byId("trajectory"), byId("timeline")]) {
  canvas.addEventListener("pointermove", event => {
    canvas.style.cursor = findTarget(event).id === undefined ? "default" : "pointer";
  });
  canvas.addEventListener("click", event => {
    const target = findTarget(event);
    if (target.id !== undefined) selectFrame(data.frames.findIndex(frame => frame.id === target.id), true);
  });
}
new ResizeObserver(drawRoute).observe(byId("route"));
