# TUM 原生电影复跑

从 Fly2Twin 根目录执行。原始 RGB-D、Phase IX 的工程试验和本轮候选 USD 都作为只读输入。每个录制进程和验收目录单独命名。运行前协调 GPU 余量与独占时段。

## 正式三臂入口

阶段 X 正式原生计划在 `run_001/film/formal/`。该目录下的 `jobs/` 保存独立进程的日志、PID 和退出码。成功的 `takes/`、`verified/`、`comparison/` 指向 `attempts/` 内对应完整记录。重复运行同一命令会跳过对应已完成的验证或录像步骤，未完成的实跑从新进程和路线起点重新开始。

```bash
r=$(realpath ../fly2twin_work/phase10_tum_quality_20261212/run_001)
p="$r/film/formal"
py=../s20_work/method_baselines/environments/pgsr_r0/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"$py" -m scripts.phase10.film.formal detach "$p" preview M-GS-old
# 预览结束后顺序独占同一张 GPU。可按 GPU 时间窗指定一个或多个臂。
"$py" -m scripts.phase10.film.formal detach "$p" capture M-GS-old M-GS-new M-RGB
# 三臂录制结束后，下列 CPU 步骤可以独立启动。
"$py" -m scripts.phase10.film.formal detach "$p" verify
"$py" -m scripts.phase10.film.formal detach "$p" score
"$py" -m scripts.phase10.film.formal detach "$p" compare
```

审阅结果后，用 `scripts/phase10/film/formal.sh summarize ARM '选片理由'` 生成 `film_metrics.json`，其中含三臂原生逐帧账本、影片和验证记录的路径与哈希。`ARM` 可为 `M-GS-old`、`M-GS-new` 或 `M-RGB`。`PHASE10_FORMAL_DIR` 可指向有相同冻结相机和开发视角计划的独立复跑目录。

## 相机计划与逐臂运行

```bash
set -euo pipefail
w=$(realpath ../fly2twin_work)
r="$w/phase10_tum_quality_20261212/run_001"
h="$w/phase9_20261211"
s="$w/phase2_20261201/m6_public_rgbd_01/survey"
extra="$w/phase9_completion_20261211/t3_holdout_001"
p="$r/film/reproduction"
py=../s20_work/method_baselines/environments/pgsr_r0/bin/python
ff=../s20_work/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
fp=../s20_work/calibration_environment/li_init_ros1/bin/ffprobe
mkdir -p "$p/native" "$p/verification"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PHASE10_DEV_PLAN="$p/dev_plan.json"
# 在新工作目录中冻结相机计划与已知开发评价清单。
CUDA_VISIBLE_DEVICES='' "$py" -m scripts.phase10.film.scout \
  "$r/display/M-RGB" "$h/eng_t0_physx_001/rigid_link_poses.jsonl" \
  "$s/registered_rgbd_tsdf.ply" "$r/display/atlas_final/layout.npz" \
  "$h/visual_t2_cad_002/cad_parts.npz" "$p/camera_plan.json" \
  --pilot-plan "$r/film/camera_plan.json" --full-preflight
CUDA_VISIBLE_DEVICES='' "$py" -m scripts.phase10.film.dev_plan \
  "$r" "$s" "$extra" scripts/phase10/audit/diagnostics.json "$p/dev_plan.json"
# 每个任务顺序独占同一 GPU。4100 MiB 是本机成功试拍前检查的最低余量。
export PHASE10_MIN_GPU_MIB=4100
scripts/phase10/film/run.sh "$r/display/M-GS-old/scene.usda" preview "$p/native/preview" "$p" M-GS-old
for arm in M-GS-old M-GS-new M-RGB; do
  scripts/phase10/film/run.sh "$r/display/$arm/scene.usda" record "$p/native/$arm" "$p" "$arm"
done
scripts/phase10/film/score.sh "$p/native_metrics" \
  "M-GS-old=$p/native/M-GS-old" "M-GS-new=$p/native/M-GS-new" "M-RGB=$p/native/M-RGB"
scripts/phase10/film/verify.sh "$p/native/M-GS-old" "$p/verification/M-GS-old"
for arm in M-GS-new M-RGB; do
  scripts/phase10/film/verify.sh "$p/native/$arm" "$p/verification/$arm" \
    --matched "$p/native/M-GS-old" --geometry-cache "$p/verification/M-GS-old/audit/geometry_cache.json"
done
CUDA_VISIBLE_DEVICES='' "$py" -m scripts.phase10.film.media pair \
  "$p/native/M-GS-old" "$p/native/M-GS-new" "$p/comparison" "$ff" "$fp"
```

## 录制和验证

- 在独立 Isaac Sim 5.0.0 进程打开当前 USD 包。程序校验实测碰撞面、Burger 模型和控制器文件哈希。留存 120 Hz CPU PhysX 的接触、车体和刚体链节。每隔四个求解 tick 留下原生 RTX PNG 和 Hydra 相机矩阵。试拍只保存前 150 帧，但运行完整求解。
- 正式镜头在 275 和 094 号实测锚点上保持原水平视场，通过垂直裁切形成 16:9。过渡使用五次平滑插值，并连续调整偏航、俯仰和焦距。从实际渲染矩阵复核逐帧光学。输出的单一渲染产品为 1920×1080，视口比例 1，启用原生尺度 DLAA，动态比例固定为 1，关闭自动曝光、超分与生成帧相关路径和运动模糊。按本机显存条件统一停用间接漫反射、反射、透射和环境遮蔽。[NVIDIA RTX 实时渲染设置](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html) [NVIDIA RTX 后处理](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_post-processing.html)
- 正式三臂使用同一块项目测量几何和同一组巡检区域面光。固定已知开发相机集为 20 张，包括 Legacy 8 张、Extra 12 张，另外保留 094、095 和 275 三张训练诊断图。用原始 640×480 光轴、相同相机和隐藏机器人渲染比较全幅 RGB、中心窗和命名诊断裁剪。按固定相机均值判断提升，分别报告 PSNR、AlexNet LPIPS、长尾和裁剪差异。
- 验证程序从实际 Hydra 视锥发射逐像素射线，求冻结实测三角面最前命中，逐链节变换 Robotis CAD 并计算其剪裁和遮挡。支持区屏幕分母包括每个非机器人原生像素。图集赋值检验使用其子集，即命中训练支持面的非机器人像素。另有同一 tick 机器人显隐、房间显隐、旧广角和正式灯光对照。只在相邻完全相同的相机上统计时间稳定性，排除两个车体包围框及其 32 像素邻域。
- `native_clean.mp4` 由原生序列直接编码。`native_technical.mp4` 增加实时求解 tick、速度、路程和支持面。`native_old_new.mp4` 将同一 tick 的两幅原生图缩小并排。逐帧解码并检查视频 PTS 等于求解 tick/120。帧哈希、原生分辨率、相机矩阵、场景包哈希和 PhysX 记录均可追溯。

## Isaac Sim 6 完整粒子场试拍入口

以下任务使用独立 GPU 时段。启动前保持完整粒子 USD 包可读，准备同版本 Isaac Sim 6 CPU PhysX 控制。验证程序从三张校准开发图的显隐对照和最后一帧的同一求解 tick 对照计算真实 RGB 变化、支持区和 CAD 可见性。

```bash
scripts/phase10/film/run6.sh "$r/display/H1-particles-four/scene.usda" pilot \
  "$p/native/isaac6_particle_pilot" "$p" H1-particles-four
CUDA_VISIBLE_DEVICES='' "$py" -m scripts.phase10.film.audit_particle \
  "$p/native/isaac6_particle_pilot" "$r/display/isaac6_t0_physics_004" \
  study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json \
  "$p/dev_plan.json" "$s/registered_rgbd_tsdf.ply" "$r/display/atlas_final/layout.npz" \
  "$h/visual_t2_cad_002/cad_parts.npz" "$p/verification/isaac6_particle_pilot" "$ff" "$fp"
```
