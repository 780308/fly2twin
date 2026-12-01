# 复跑 Windsor 全链

从 Phase II 工作树运行，在 `fly2twin_work/phase2_20261201` 下指定一个新的运行目录。复用原版 VGGT 权重与固定依赖，CUDA 阶段沿用 M4 的本机锁、显存余量和温度门。下面的 `m7_ready` 指向已验证源下载和 PyAV 依赖。若从网上重新下载同一源，可用记录中的 URL 和 SHA-256 复核收到的完整 MP4。

```bash
source scripts/truck/env.sh
m7_ready="$FLY2TWIN_WORK/phase2_20261201/m7_video_01"
m7_root="$FLY2TWIN_WORK/phase2_20261201/m7_repeat_$(date -u +%Y%m%dT%H%M%S)"
m7_code=study/phase2/2026-12-01/M7_raw_video
m7_python="$FLY2TWIN_WORK/environment/native/bin/python"
m7_pgsr=../s20_work/method_baselines/environments/pgsr_r0/bin/python
mkdir -p "$m7_root"
cp "$m7_ready/windsor.mp4" "$m7_root/windsor.mp4"
sha256sum "$m7_root/windsor.mp4" > "$m7_root/video.sha256"
ffprobe -v error -select_streams v:0 -show_streams -show_format -of json "$m7_root/windsor.mp4" > "$m7_root/source_ffprobe.json"
CUDA_VISIBLE_DEVICES= PYTHONPATH="$m7_ready/video_packages:$PYTHONPATH" "$m7_python" -B -u "$m7_code/extract.py" \
  --video "$m7_root/windsor.mp4" --out "$m7_root/extract" --bins 176 --long-edge 1280 --scan-width 384
"$m7_python" -B -u "$m7_code/prepare.py" freeze "$m7_root"
CUDA_VISIBLE_DEVICES= "$m7_python" -B -u -m recon.video.sfm --out "$m7_root/camera" \
  --images "$m7_root/extract/frames_sfm" --keep "$m7_root/extract/frames_sfm" \
  --sfm-mode incremental --camera-model SIMPLE_RADIAL --cpu-mapping --fix-principal-point --model-only \
  --max-features 3072 --max-image-size 1152 --overlap 12 --loop-keyframes 48 --loop-max-pairs 160 --threads 8 --timeout 600
"$m7_python" -B -u "$m7_code/prepare.py" adapt "$m7_root"
"$m7_python" -B -u "$m7_code/pipeline.py" run "$m7_root"
CUDA_VISIBLE_DEVICES= "$m7_pgsr" -B -u "$m7_code/package.py" "$m7_root"
node "$m7_code/browser.cjs" "$m7_root" "$m7_python"
```

桌面浏览器可在本机通过以下入口打开完整展示。网页加载高画质 SPZ，提供点云、完整 PLY、表面、碰撞、漫游和固定留出视角。科学评分取独立重开的全精度 Gaussian PLY，网页包使用量化 SPZ。

```bash
python -B -m scripts.reproduction.round2_serve --root "$m7_root/showcase" --port 8766
```
