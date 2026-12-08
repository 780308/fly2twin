# 实践 A · RGB 像素到 Gaussian

沿 Windsor 实拍第 18 帧从原视频找到同一像素，跟踪到点云融合和训练初始行。将本次输出保存到新目录。Phase IV 的历史数字是校验对照。

```bash
W=../fly2twin_work
out="$W/phase6_20261208/teaching_pixel_practice_01"
p4=study/phase4/2026-12-08/teaching
mkdir -p "$out"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 ../s20_work/floor9_minimal_scene_pilot/environment/bin/python -B \
  "$p4/trace_pixel.py" "$W/phase2_20261201/m7_video_01" "$out"
"$W/environment/native/bin/python" -B scripts/phase6/teaching/trace_pixel_source.py \
  "$W/phase2_20261201/m7_video_01" "$out/pixel_trace.json" "$out/pixel_source_trace.json" \
  --ffmpeg ../s20_work/calibration_environment/li_init_ros1/bin/ffmpeg
cmp "$p4/pixel_trace.json" "$out/pixel_trace.json"
```

1. 从视频 PTS 计算秒，写出 (u,v) 在源、JPEG、pinhole 以及深度网格的坐标变换过程。
2. 以自己的公式复算 camera-z、射线、相机点、工作系点。任选一个通过及一个拒绝的邻帧，解释其支持票。
3. 用 `fusion/initial.npz` 和 `asset/train/init_indices.npy` 读同一初始点，核对初始化行、尺度和 SH DC。说明为什么训练最终模型采用不同的索引语义。

提交计算、所用源文件、关键命令以及一次失败案例定位。本人状态 `pending`。

[主教程第 3 节](../FLY2TWIN_PIPELINE_MASTER_TUTORIAL.md#3-从带置信度的像素到可训练的-gaussian) · [原像素图](../../../../phase4/2026-12-08/teaching/pixel_trace.png)
