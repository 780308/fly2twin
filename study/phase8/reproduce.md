# 重开场景与复现巡航

## 观看与校验

将交付目录整体复制到本机，双击 `index.html`。网页和两段视频均支持离线播放。用播放器单独打开 `robot_patrol_real_scene_final.mp4` 也可观看。校验文件覆盖展示页、视频、场景、原始记录与源码。

```bash
sha256sum -c artifacts.sha256
unzip scene_package.zip -d scene
unzip evidence.zip -d evidence
```

在 Isaac Sim 5.0.0 中打开 `scene/robot_patrol_real_scene.usda`。保持各子层和机器人依赖的相对目录位置。正式机位与灯光在录制时写入会话层，可用下述 preview 命令复现。显示用碰撞网格叠加只在静态预览中打开。

## 使用已打包的场景复现

在 Linux 项目 checkout 中运行。随包的 `source.zip` 保存录制与验收所用的脚本，可解压到同版本 Git checkout。本次正式录像的逐文件源码和原始 SHA 清单另存为 `recorded_source.zip`。重现正式录像时将此包覆盖至源码目录，在仓库根执行 `sha256sum -c recorded_code.sha256` 即可核对。原机使用 Docker、NVIDIA Container Toolkit、Isaac Sim 5.0.0 本地镜像 `isaac-sim-5.0.0-turbovnc:local`。录制采用宿主驱动匹配的图形库，位置可通过 `PHASE8_NVIDIA_GRAPHICS` 指定。CPU 短程重开可以独立运行。宿主封装使用 Python 3.11、Pillow、NumPy、带 libass 和 libx264 的 FFmpeg；中文短字幕使用 Noto Sans CJK SC。

```bash
# 在仓库根目录执行。将下列交付目录改为本机解压位置。
delivery=$(realpath ../fly2twin_work/phase8_20261210/delivery_001)
trial=$(mktemp -d)
unzip -q "$delivery/scene_package.zip" -d "$trial/scene"
stage="$trial/scene/robot_patrol_real_scene.usda"
bash scripts/phase8/film/run.sh "$stage" preview "$trial/preview"
bash scripts/phase8/film/run.sh "$stage" short "$trial/short"
bash scripts/phase8/film/run.sh "$stage" rehearsal "$trial/rehearsal"
bash scripts/phase8/film/run.sh "$stage" record "$trial/record"
bash scripts/phase8/verify/reopen.sh "$stage" "$trial/independent_cold_open"

py=$(realpath ../fly2twin_work/environment/native/bin/python)
ffmpeg=$(realpath ../s20_work/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2)
ffprobe=$(realpath ../s20_work/calibration_environment/li_init_ros1/bin/ffprobe)
"$py" scripts/phase8/film/encode.py "$trial/record" "$trial/media" --ffmpeg "$ffmpeg" --ffprobe "$ffprobe"
"$py" scripts/phase8/delivery/technical.py "$trial/record" "$trial/media/robot_patrol_real_scene_final.mp4" \
    "$trial/media/robot_patrol_technical_demo.mp4" --ffmpeg "$ffmpeg"
```

`scripts/phase8/film/config.json` 记录米制路点、圈数、开头和停车时长、各镜头的相机位置与焦距。`case_spec.json` 和 `film_config.json` 保存每次运行实际采用的参数。轨迹的 `tick` 可与 `native_frames.jsonl` 中的物理步联接，`video_receipt.json` 的 `frame_mapping` 给出最终影片帧号和原生 PNG 的 SHA-256。所有实验输出目录均使用新名称。

## 从历史输入重建 USD

原机保留 Phase II 彩色 TSDF、Phase VI 碰撞/动力学包与四个官方 CAD 文件。构建脚本使用含 OpenUSD、NumPy 与 SciPy 的环境。首次下载四个 STL 需要访问 ROBOTIS；已打包的四个源文件也可作为离线输入。

```bash
work=$(realpath ../fly2twin_work)
trial=$(mktemp -d)
usdpy=$(realpath ../s20_work/floor9_minimal_scene_pilot/environment/bin/python)
"$usdpy" scripts/phase8/scene/build_room.py "$work" "$trial/room"
"$usdpy" scripts/phase8/robot/assets.py "$trial/source_cad"
"$usdpy" scripts/phase8/robot/build.py "$trial/room" "$trial/source_cad" "$trial/package"
"$usdpy" scripts/phase8/verify/assets.py "$trial/package/robot_patrol_real_scene.usda" "$work" "$trial/asset_audit.json"
```

核验正式路线时，再用 `scripts/phase8/scene/check_alignment.py WORK PACKAGE NEW_JSON --trajectory TRAJECTORY_CSV`。它以实际轨迹及轮地位置比较 TSDF 地板、冻结物理地面和车体高度范围内的测得几何。TUM 原始 RGB-D 及其动作捕捉位姿的注册说明见场景报告。

单独检查车底时使用版本化的底盘机位配置。它只在装配静图的会话层隐藏环境，视口能观察两只轮和被动支撑的位置。执行该步使用当前验收源码，先前 `recorded_source.zip` 保留的是正式录像时使用的版本。

```bash
PHASE8_FILM_CONFIG="$PWD/scripts/phase8/film/assembly_preview.json" \
  bash scripts/phase8/film/run.sh "$stage" preview "$trial/assembly"
```

## 重建离线交付

`study/phase8/delivery_spec.json` 列出正式运行、独立复核、视频及预览各自的工作目录。依据这些输入可在新目录生成同样的展示页与数据包。在其他机器上先调整清单中工作盘路径。合成技术版所用代码和提取静图的依据均在源码与原始记录中。

```bash
"$py" scripts/phase8/delivery/package.py study/phase8/delivery_spec.json "$trial/delivery"
"$py" scripts/phase8/delivery/check.py "$trial/delivery" --ffmpeg "$ffmpeg" --ffprobe "$ffprobe"
```
