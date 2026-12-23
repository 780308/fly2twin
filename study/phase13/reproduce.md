# 复跑手册

按下列顺序可从随库表格、单个资产包，逐步走到空目录重建、评分与外部复测。**本轮跑的是同一台 Linux 服务器，已有环境。** GPU 任务串行。旧研究工作树、`fixed`、生产环境与已签收产物不需要修改。外部项目、额外物理测试和复核有各自入口，主命令不隐式安装依赖、下载项目或开放服务。

## 1　只读复核

下列练习只需 Python 3.10+ 与检出的仓库。原工作树保留了用户的计划和配置。服务器研究树为 `/home/dongxianghong/projects/fly2twin_phase13_20261223`，分支 `research/phase13-real2sim-assets-2026-12-23`。离开服务器也可在同分支根运行。

```bash
cd /home/dongxianghong/projects/fly2twin_phase13_20261223
python3 -B -m scripts.phase13.lesson pixel
for q in photo retrieval safety conflict; do python3 -B -m scripts.phase13.lesson "$q"; done
```

应看到第 412 步的重投影 (322.734, 237.681)，照片独立路径 9/9 对齐、fr3 开发 A 首位 10/40 和 10/14、ICL 开发误封 2/14、圆柱侵入约 46.11 mm。另可[本地打开离线查看器](replay/README.md)。服务器上只重开一个 A 资产需约两秒，见[包校验命令](artifacts.md)。

## 2　服务器和原始输入

在同一个 Bash 会话执行，`work` 每次选择全新路径。以下默认已部署[服务器配置](../../scripts/phase12/server.json)。配置的相对路径以研究仓库根为准。主入口用系统 Python 管理进程，读取配置后分别用 CPU 与原生 Python。不要将这两个解释器解引用为系统 bin 路径。

```bash
set -euo pipefail
BASE=/home/dongxianghong/projects
cd "$BASE/fly2twin_phase13_20261223"
W="$BASE/fly2twin_work/phase13_real2sim"
P12="$BASE/fly2twin_work/phase12_tum_real2sim_20261217"
PY="$BASE/s20_work/method_baselines/environments/pgsr_r0/bin/python"
NATIVE="$BASE/fly2twin_work/environment/native/bin/python"
work=$(mktemp -d "$W/ops/repeat_XXXXXX")
printf '%s\n' "$work"
git rev-parse HEAD
df -h "$W"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv
for s in fr1 fr3 icl; do
  python3 -B -m scripts.phase13 preflight --scene "$s" --route A > "$work/$s.json"
done
```

本轮系统入口需要 Linux、Docker、bubblewrap、strace、GNU time、NVIDIA 工具和可检查的本地 Isaac Sim 5.0.0 容器。主流程安全线 50 GiB，离线解压前至少 60 GiB，完整实验另留工作空间。GPU 阶段在进入前查卡并加锁，主线阈值 4,100 MiB。预检检查 A 的清单、图像容器身份、机器人、CPU 依赖与空间，不会为 ABC 预热 CUDA。ABC 进入相应阶段另查扩展和权重。

本机预检记录为 `$W/ops/preflight_001/old_preflight.json`。两环境均为 Python 3.11.16、OpenUSD 25.11、NumPy 1.26.4、SciPy 1.15.3、OpenCV 4.11、PyTorch 2.7.0+cu128。CPU 侧用 Open3D 0.19.0，原生侧用 Numba 0.68.1、gsplat 1.5.3、fused_ssim 和预编译扩展。另有 torchmetrics 1.7.4、AlexNet 与 LPIPS 校准文件、FFmpeg 7.0.2 和 ffprobe 8.1.2。依赖来源参照 [XII 的部署](../phase12/reproduce.md)。新机器需自行提供相容环境和授权容器，`run` / `preflight` 可用 `--config` 指定副本。未验证异机安装。

| 场景 | 默认原始目录 | 核验点 |
|---|---|---|
| fr1 | `$BASE/fly2twin_work/phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room` | 2,726 文件。RGB、深度、动捕、加速度及时间索引。保留旧断言 |
| fr3 | `$W/fr3/input_001/raw/rgbd_dataset_freiburg3_long_office_household` | 5,098 文件。按校正 K、深度单位、RGB/深度一一匹配、插值与缓冲检查 |
| icl | `$W/icl/input_001/raw` | 3,021 文件，含对应版本的 `.sim`。独立参考 `$W/icl/reference_001/raw/living-room.obj` 仅在评分端使用 |

[数据来源和许可](external.md) · [深度、坐标、分组与位姿](engineering.md) · [身份、命令、实际 PID 与失败回执](runs.json)。调度器为身份校验会读取全体原始文件，无权据此把留出图像内容用于训练或建图。新场景实际 PNG 使用见[读取审计](evidence/inputs.json)。

## 3　空目录从头构建三场 A

`acquire` 优先使用服务器已有的 5 份压缩包或位姿文件。默认完全离线。缺少公开原始文件时可在**另一个新目录**增加 `--download`，下载后仍要与已登记 SHA-256 一致。下载来源存于 [acquire.py](../../scripts/phase13/acquire.py) 和 [downloads](runs.json)。冷复验实际使用下列步骤，换路径重新提取 10,845 个文件。

```bash
python3 -B -m scripts.phase13.acquire --cache "$W" --out "$work/data"
for s in fr3 icl fr1; do
  raw=$(python3 -c 'import sys,json;print(json.load(open(sys.argv[1]))["scenes"][sys.argv[2]]["path"])' "$work/data/acquisition.json" "$s")
  python3 -B -m scripts.phase13 run --scene "$s" --root "$work/runs" --raw "$raw" --route A | tee "$work/$s.run.log"
  python3 -B -m scripts.phase13 verify "$work/runs/$s/run_001" --route A | tee "$work/$s.verify.log"
done
```

只要一套 fr3 资产时，可跳过整个循环，直接用 `python3 -B -m scripts.phase13 run --scene fr3 --root "$work/minimal" --raw "$W/fr3/input_001/raw/rgbd_dataset_freiburg3_long_office_household" --route A --through A`，这会在 A 已重开、试拍和签收后主动暂停。用 `python3 -B -m scripts.phase13 resume "$work/minimal/fr3/run_001" --route A` 再补固定查询。默认新建编号递增，记录输出路径，续跑使用实际编号。

A 完整命令在 fr1 还跑 CPU PhysX 和 9 张机载检查图，创建 602 请求。fr3、icl 的 A 主命令到静态查询。对应原始回执 `$W/ops/cold_001`，重建对比为 [18+14+14 项](evidence/cold.json)。[附加短轮驱](physical/exploration.md)与冻结的静态比较独立运行。

## 4　从同一批 A 继续跑完整 B、C 和评分

以下接步骤 3 的三场循环。共享单卡顺序执行，不并发跑 VR 或其他 GPU 重任务。两场各训一份 50k H2，先跑开发。fr3 的确认使用已锁定的配方，适用于**复跑已公布结果**，新方法不得把这组公开结果当新盲测。

```bash
r1="$work/runs/fr1/run_001"
r3="$work/runs/fr3/run_001"
ri="$work/runs/icl/run_001"
python3 -B -m scripts.phase13 resume "$r1" --route ABC --split dev
python3 -B -m scripts.phase13 verify "$r1" --route ABC
python3 -B -m scripts.phase13 resume "$r3" --route ABC --split dev
python3 -B -m scripts.phase13 resume "$r3" --route ABC --split confirm
python3 -B -m scripts.phase13 verify "$r3" --route ABC --split confirm
python3 -B -m scripts.phase13 verify "$r3" --route A
python3 -B -m scripts.phase13.input_audit "$r1" "$r3" "$ri" --out "$work/inputs.json"
```

主线生成 `A/scene`、`B/scene`、`train/model/export`、`poses_*`、`gallery_*`、`dev_*`、`score_dev`。fr1 另有 `dry`、`dry_B`、`paired_physics`、`onboard`、`motion_*`。fr3 另有 `confirm_*`、`score_confirm`。各臂 `render_manifest.json` 记录实际后端、时钟与文件名。`verify` 重查失效关系、重开网格，生成本次日志，**会写本次运行目录的状态文件**。请在自己新建的 run 上使用。C 的脱离原卷重渲染见[归档步骤](artifacts.md)。本轮各阶段按实际的分段暂停与恢复运行，[主清单](runs.json)保留当时命令和提交，不承诺再次训练模型字节完全相同。

## 5　中断时怎样恢复

先查 `status.json`、`logs/<attempt>/attempt.json` 和当前阶段日志。确认 PID、进程启动时间、容器与目录对应。程序检查运行锁、原始指纹、上游产物、配置与实际依赖源码。已确认上个进程退出后，按原来目标继续。例如 fr3 完整确认应使用下列命令。若在开发阶段中断，保持 `--split dev`。

```bash
cat "$r3/status.json"
python3 -B -m scripts.phase13 resume "$r3" --route ABC --split confirm
python3 -B -m scripts.phase13 verify "$r3" --route ABC --split confirm
```

`verify` 拒绝过期结果，`resume` 将失效子树移到 `superseded` 并重算需要的部分。真实 fr3 训练日志到 34,700 步，外层退出 143，核对后从已落盘的 34,500 步重算到 50,000。另一次演练只在独立副本中中断自己的确认评分子进程。已有完整的服务器源可直接作下列只读输入。

```bash
python3 -B -m scripts.phase13.recovery "$W/fr3/run_001" "$work/rehearsal"
```

[7 步回执](evidence/recovery.json)用时 141.32 s。缺失签收先拒绝，恢复仅重算确认评分。随后诊断最差例数改 3→4，再次拒绝旧参数并只重算两项评分。训练签收、PLY 摘要和 mtime、优化器、两份逐例表不变。原运行未被信号或写入触及。

## 6　使用正式批重算分析与影片

下列命令从步骤 2 的变量开始即可。`report`、`replay` 和外部对照使用已完成的正式批布局与正式 VR 输出。更换 run 编号时需要相应的外部输出和清单，不能套用旧相机。第一条启动隔离 CPU 评分，余下 CPU 环境只在子 shell 内生效。

```bash
python3 -B -m scripts.phase13.auxiliary --run "$W/fr3/run_001" --out "$work/vr_score" \
  --split confirm --vr "$W/vr/fr3_001"
(
  export PYTHONPATH="$P12/fixed/software/usd_python:$W/physical/run_001/site:$BASE/fly2twin_work/environment/truck/metrics"
  export TORCH_HOME="$BASE/fly2twin_work/models/torch" CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=3
  "$PY" -B -m scripts.phase13.report --root "$W" --out "$work/visual"
  cmp "$work/visual/fr3_confirm.csv" study/phase13/visual/fr3_confirm.csv
  "$PY" -B -m scripts.phase13.recheck --root "$W" --cold "$W/ops/cold_001" --out "$work/export"
  "$PY" -B -m scripts.phase13.replay --root "$W" --out "$work/replay"
  cmp "$work/replay/data.js" study/phase13/replay/data.js
  "$PY" -B -m scripts.phase13.film --run "$W/fr1/run_002" --out "$work/movie" --crf 22
  "$PY" -B -m unittest discover -s recon_core/tests -v
  "$PY" -B -m unittest -v scripts.phase12.test_recipe scripts.phase13.test_evidence scripts.phase13.physical.test_admission scripts.phase13.habitat.test_pack_tum
)
```

重跑 `auxiliary` 的 fr1 开发时选 `fr1/run_002`、`vr/fr1_001` 和 `--split dev`，fr3 开发保留 fr3 路径换开发分组即可。`film` 另用 `--crf 17` 可生成母片。影片验收需完整解码 602 帧、30 fps，不能只检查容器头。初次和修正轮角后的运动重放像素完全相同，延迟各有原始记录。`ops/tests_001` 共 45 个测试通过，`ops/reproduce_001` 再核验三个预检、fr3 A 重开、视觉逐例和汇总、冷批及离线数据。另在 `ops/manual_001` 直接从本段命令单独执行，确认逐例 CSV、网页数据和 7,573,071 B 的 MP4 与已交付文件字节相同，45 个测试再次全部通过。

## 7　外部和物理试验

| 可以重复的试验 | 入口与运行边界 |
|---|---|
| VR-Robo CUDA 原版、裁剪补丁、七个确定机位、两场配对和两次同步 | [准备、调用与冒烟](vr/README.md)。已有 `$BASE/VR-Robo`，先核对提交，无需另取。保留官方组件各自许可。 |
| Habitat-GS 真实场景、CPU NavMesh、无头 RGB-D、自建转换 | [独立环境与命令](habitat/REPRODUCE.md)、[运行与失败](habitat/STATUS.md)、[高度场诊断](habitat/diagnostic.md)。已有源在 `$W/habitat/run_001`。 |
| 冻结的 192 查询与参考 OBJ | [静态短段](physical/README.md)、[两遍候选准入](physical/admission_replay.md)。用完整 Git 历史读取锁定提交 `76988e84f7cd06fe14337919a880c04533814a2d`，原端点和网格摘要必须相符。 |
| 有向车形、额外轮驱、训练深度回投 | [有向扫掠](physical/oriented.md)、[低机位和守卫](physical/exploration.md)。静态碰撞证据、保护拒绝和实走里程分开。 |
| 视频、逐路径和像素离线查看 | [桌面和移动视口的断网测试](replay/README.md)。 |

[研究结论](README.md) · [服务器取回](artifacts.md) · [独立复核](review.md) · [成本](cost.md)
