import * as THREE from 'three';
import { SplatLoader, SplatMesh, SparkRenderer } from '@sparkjsdev/spark';
import { OrbitControls } from './vendor/OrbitControls.js';
import { PLYLoader } from './vendor/PLYLoader.js';

const element = (id) => document.getElementById(id);
const stage = element('stage');
const status = element('scene-status');
const sceneSelect = element('scene-select');
const params = new URLSearchParams(location.search);
const key = params.get('scene') === 'counter' ? 'counter' : 's20';
const gaussianUrl = `./assets/${key}/gaussians.spz`;
const pointUrl = `./assets/${key}/cloud.ply`;
const formatCount = new Intl.NumberFormat('zh-CN');

sceneSelect.value = key;
sceneSelect.addEventListener('change', () => {
  location.href = `./scene.html?scene=${sceneSelect.value}`;
});
element('download-splat').href = gaussianUrl;
element('download-points').href = pointUrl;
element('download-full').hidden = key !== 's20';

function showError(message, detail) {
  status.dataset.error = '';
  status.title = detail instanceof Error ? detail.message : String(detail);
  status.textContent = `${message} `;
  const fallback = document.createElement('a');
  fallback.href = './#film';
  fallback.textContent = '查看正片';
  status.append(fallback);
}

async function openScene() {
  const response = await fetch('./assets/models.json');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const config = (await response.json())[key];
  const count = formatCount.format(config.gaussians.gaussians);
  const pointCount = formatCount.format(config.point_count);
  element('scene-name').textContent = config.name;
  element('scene-details').textContent = `量化 SH3 · ${count} 个高斯 · ${pointCount} 个融合点 · 机位 ${config.source_frame}`;
  document.title = `${config.name} · Fly2Twin 三维场景`;

  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
  const gl = renderer.getContext();
  const gpuInfo = gl.getExtension('WEBGL_debug_renderer_info');
  const gpuName = gl.getParameter(gpuInfo?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
  const software = /swiftshader|llvmpipe|software/i.test(gpuName);
  renderer.setPixelRatio(software ? .55 : Math.min(devicePixelRatio, 1.5));
  element('software-note').hidden = !software;
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute('aria-label', `${config.name} 交互三维画布`);
  stage.prepend(renderer.domElement);
  renderer.domElement.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    showError('图形上下文已丢失，请刷新页面。', 'WebGL context lost');
  });

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#17221e');
  const camera = new THREE.PerspectiveCamera(50, 1, config.extent * .0005, config.extent * 40);
  const spark = new SparkRenderer({
    renderer,
    maxStdDev: Math.sqrt(8),
    maxPixelRadius: software ? 75 : 512,
    minAlpha: .5 / 255,
    view: { sortRadial: false, sortDistance: config.extent * .012, sort360: false },
  });
  scene.add(spark);

  let controls;
  let active = 'splat';
  let splat;
  let points;
  let generation = 0;
  let currentFrame = null;
  let view = 'capture';
  let settleTimer;
  let moveTimer;

  function draw() {
    currentFrame = null;
    renderer.render(scene, camera);
  }

  function requestDraw() {
    if (currentFrame === null) currentFrame = requestAnimationFrame(draw);
  }

  function wake() {
    clearTimeout(moveTimer);
    clearTimeout(settleTimer);
    requestDraw();
    if (active === 'splat' && splat) settleTimer = setTimeout(drawAfterSort, 90);
  }

  function move() {
    if (!software || active !== 'splat') {
      wake();
      return;
    }
    clearTimeout(moveTimer);
    clearTimeout(settleTimer);
    moveTimer = setTimeout(wake, 115);
  }

  function drawAfterSort() {
    // Wait between paints so Spark can finish its accumulator update and depth sort.
    if (spark.defaultView.sorting || spark.defaultView.pending || spark.pendingUpdate?.scene) {
      settleTimer = setTimeout(drawAfterSort, 25);
    } else {
      requestDraw();
    }
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = stage;
    if (!width || !height) return;
    camera.aspect = width / height;
    const fittedFov = THREE.MathUtils.radToDeg(2 * Math.atan(
      Math.tan(THREE.MathUtils.degToRad(config.capture_fov.horizontal_deg) / 2) / camera.aspect,
    ));
    camera.fov = view === 'capture' ? Math.min(config.capture_fov.vertical_deg, fittedFov) : 50;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    wake();
  }

  function setView(next) {
    view = next;
    if (controls) {
      controls.stopListenToKeyEvents();
      controls.dispose();
    }
    const target = new THREE.Vector3();
    if (next === 'capture') {
      target.fromArray(config.target);
      camera.position.fromArray(config.position);
      camera.up.fromArray(config.camera_up).normalize();
    } else {
      target.fromArray(config.bounds_center);
      camera.up.fromArray(config.overview_up).normalize();
      const offset = new THREE.Vector3().fromArray(config.position).sub(target);
      offset.addScaledVector(camera.up, -offset.dot(camera.up)).normalize();
      camera.position.copy(target).addScaledVector(offset, config.extent * .85);
      camera.position.addScaledVector(camera.up, config.extent * .74);
    }
    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(target);
    controls.minDistance = config.extent * .01;
    controls.maxDistance = config.extent * 4;
    controls.update();
    controls.listenToKeyEvents(renderer.domElement);
    controls.addEventListener('change', move);
    resize();
  }

  function loadSplat(progress) {
    return new SplatLoader().loadAsync(gaussianUrl, progress).then(async (packed) => {
      if (packed.numSplats !== config.gaussians.gaussians || !packed.extra.sh3) {
        packed.dispose();
        throw new Error('Unexpected Gaussian count or missing SH3');
      }
      const mesh = new SplatMesh({ packedSplats: packed });
      mesh.maxSh = 3;
      await mesh.initialized;
      return mesh;
    });
  }

  function loadPoints(progress) {
    return new PLYLoader().loadAsync(pointUrl, progress).then((geometry) => {
      if (geometry.getAttribute('position').count !== config.point_count) {
        geometry.dispose();
        throw new Error('Unexpected point count');
      }
      return new THREE.Points(geometry, new THREE.PointsMaterial({
        color: 0xffffff, size: 2.3, sizeAttenuation: false, vertexColors: true,
      }));
    });
  }

  async function show(next) {
    active = next;
    const request = ++generation;
    const isSplat = active === 'splat';
    const label = isSplat ? '三维高斯' : '融合点云';
    const size = isSplat ? config.gaussians.bytes : config.cloud_bytes;
    element('show-splat').setAttribute('aria-pressed', String(isSplat));
    element('show-points').setAttribute('aria-pressed', String(!isSplat));
    delete status.dataset.error;
    status.removeAttribute('title');
    status.textContent = `正在加载${label}…`;
    stage.dataset.loading = next;
    delete stage.dataset.ready;
    const progress = ({ loaded }) => {
      if (request !== generation) return;
      status.textContent = loaded >= size ? `正在解码${label}…` :
        `正在下载${label} ${Math.min(99, Math.floor(loaded / size * 100))}%`;
    };

    try {
      const mesh = isSplat ? splat ?? await loadSplat(progress) : points ?? await loadPoints(progress);
      if (request !== generation) {
        if (isSplat && mesh !== splat) mesh.dispose();
        if (!isSplat && mesh !== points) {
          mesh.geometry.dispose();
          mesh.material.dispose();
        }
        return;
      }
      if (isSplat) splat = mesh;
      else points = mesh;
      if (splat) splat.visible = isSplat;
      if (points) points.visible = !isSplat;
      spark.visible = isSplat;
      scene.add(mesh);
      status.textContent = isSplat ? `量化 SH3 · ${count} 个高斯` : `彩色融合点云 · ${pointCount} 个点`;
      stage.dataset.ready = active;
      wake();
    } catch (error) {
      if (request === generation) showError(`${label}加载失败。`, error);
    } finally {
      if (request === generation) delete stage.dataset.loading;
    }
  }

  element('show-splat').addEventListener('click', () => show('splat'));
  element('show-points').addEventListener('click', () => show('points'));
  element('capture').addEventListener('click', () => setView('capture'));
  element('overview').addEventListener('click', () => setView('overview'));
  element('fullscreen').hidden = !stage.requestFullscreen;
  element('fullscreen').addEventListener('click', () => stage.requestFullscreen().catch(() => {}));
  new ResizeObserver(resize).observe(stage);
  setView('capture');
  await show(params.get('view') === 'points' ? 'points' : 'splat');
}

openScene().catch((error) => showError('场景打开失败，请检查浏览器的 WebGL 2 支持或刷新页面。', error));
