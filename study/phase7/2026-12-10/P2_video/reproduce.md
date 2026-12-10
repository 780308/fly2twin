# 从同一 Isaac Sim 进程录制真正的巡航

本机采集使用 Isaac Sim 5.0.0 原生 Hydra RTX 视口。差速轮驱动和 CPU PhysX 在同一进程中以 120 Hz 推进。每隔 8 步暂停推进仿真时钟，等待对应相机的新渲染完成，再写出 1280 × 720 图像（原生 15 fps）。跟随相机每帧检查到机器人是否有碰撞遮挡，车载相机跟随完整基座姿态，俯视相机固定。新路线、实走曲线和实际回波从运行中的控制器与传感器取得。[捕获入口](../../../../scripts/phase7/video/record.py) · [相机及渲染回执](../../../../scripts/phase7/video/viewport.py)

### 在本机录制全部用例并生成影片

运行以下命令会依次启动四个独立 Isaac 进程，使用一张 GPU 串行录制。需要一个空输出位置，原始帧、采集账本和物理日志都保留在服务器。输出 H.264、1920 × 1080、30 fps；显示帧复用最近的真实原始帧，另保存调速、定格和源时间映射。中文字体来自本机 Noto Sans CJK。[一键录制](../../../../scripts/phase7/video/run_delivery.sh) · [视频编码及字幕](../../../../scripts/phase7/video/encode.py)

```bash
cd /home/dongxianghong/projects/fly2twin_phase7_20261210
r=../fly2twin_work/phase7_20261210
out=$(mktemp -d "$r/recording_XXXXXXXX")
export PHASE7_FFMPEG=/home/dongxianghong/projects/s20_work/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
export PHASE7_FFPROBE=/home/dongxianghong/projects/s20_work/calibration_environment/li_init_ros1/bin/ffprobe
export PHASE7_VIDEO_PYTHON="$PWD/../fly2twin_work/environment/native/bin/python"
scripts/phase7/video/run_delivery.sh "$r/p0_s20_001" \
  study/phase7/2026-12-10/P1_robot_patrol/experiment.json "$out/raw" "$out/video"
(cd "$out/video" && sha256sum --quiet -c artifacts.sha256)
"$PHASE7_VIDEO_PYTHON" scripts/phase7/review/media.py "$out/video" "$r/p1_patrol_001" \
  --ffmpeg "$PHASE7_FFMPEG" --ffprobe "$PHASE7_FFPROBE"
```

最后一条命令完整解码所有影片，读取各输出帧映射，复算源 PNG 哈希，并比较新录制与正式 CPU 运行的原始轨迹和接触记录。它用原生 Hydra 视图矩阵独立复核机位与朝向，生成本地可打开的 `review.html` 和 `media_readback.json`。[读回与本地播放索引](../../../../scripts/phase7/review/media.py)

### 打开本轮交付

[全部七段的本地播放页](../../../../../fly2twin_work/phase7_20261210/video_delivery_003/review.html) · [直接打开 79.7 秒主片](../../../../../fly2twin_work/phase7_20261210/video_delivery_003/s20_isaacsim_patrol_demo.mp4) · [实际解码的六张预览](main_review.webp)

| 主片时间 | 内容 |
|---|---|
| 0–8 s | 九楼实测三维几何全貌定格 |
| 8–31.73 s | A，第三人称跟随，1.25 倍速完整闭环 |
| 31.73–43.67 s | B，局部双侧有实测障碍的掉头，全段原速 |
| 43.67–70.70 s | C，测试块出现、五束发现、停车更新和继续前进；44.60–52.60 s 为四分之一速 |
| 70.70–79.70 s | C，同一次试验的同步俯视复盘与终点定格 |

核对 C 的字幕时，物理事件的 tick 与第一张已包含事件的画面各自列账。例如障碍在 tick 136 载入，下一张可见画面为 tick 144，对应主片 45.667 s；检测及制动在 tick 168，请从主片 46.733 s 的 tick 176 画面看起。主片约 48.867 s 可辨占据格与新路线。本轮累计 2,001 张原始图像，七部片共解码 6,029 帧。主片约 79.7 s，单项附片以原速展示并保留末帧。[事件与输出帧对照](event_times.csv) · [采集与剪辑时间表](video_receipt.json) · [独立解码与机位复核](media_readback.json)
