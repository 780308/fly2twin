# 在 RTX PRO 6000 上复现

本包对应 Freiburg1 Room 的 362 张训练图、两组各 91 张开发图和一组锁定的最终视觉检查图。训练、评价、录制入口共用 `evidence/selected_config.json`，其中记录获选实验、模型、场景和影片输入。

## 打开与重放

第一次校验时在交付目录运行 `python3 reproduce/verify_bundle.py`。在原服务器加 `--server` 可以同时核验三组共 1,806 张源 PNG 和外部检查点。

在本交付目录执行 `python3 -m http.server 8100 --bind 127.0.0.1`，访问 `http://127.0.0.1:8100/`。影片也可由 MP4 播放器直接打开。用 Isaac 打开 `isaac/scene.usda` 时保留同级资源。回放 MP4 只需这些本地文件。

## 重新执行

服务器上的源码工作树为 `/home/dongxianghong/projects/fly2twin_phase10_20261212`。工作树的同级目录包含冻结的 TUM 数据及环境。训练更新、CUDA 栅格化和 Isaac 录像在单卡上依次执行。训练入口会检查剩余显存，并给其他任务保留余量。原始分辨率下的实测峰值及模型数量上限见交付清单和训练配置。用 `nvidia-smi` 预留至少 4,100 MiB 空闲显存，实测正式 H2 seed 42 的 Torch reserved 峰值约 2,830 MiB。4K 贴图采用同一份冻结的 UV 分配，需从原始数据开始重新选择时为构建命令设置 `PHASE10_REGENERATE_LAYOUT=1`，新布局会与基准核对。以下命令从交付目录运行，输出参数须指向尚未建立的路径。重训示例重新烘焙高斯纹理，主片采用下方的训练照片纹理。

```bash
export PHASE10_DELIVERY="$PWD"
out=$(mktemp -d "${TMPDIR:-/tmp}/fly2twin-phase10-XXXXXX")
bash reproduce/train_best.sh "$out/train"
bash reproduce/evaluate.sh "$out/development" "$out/train/model/export"
bash reproduce/build_scene.sh "$out/scene" M-GS-new "$out/train/model/export"
bash reproduce/record_native.sh "$out/record" "$out/scene/isaac/scene.usda" record M-GS-new
```

若只需在本机核验交付的精确 PLY 与 USD，可直接运行下面两条命令。训练随机数、密度策略和相机顺序均随检查点保存。并行 CUDA 浮点运算的数值差异见恢复验证回执。

```bash
bash reproduce/evaluate.sh "$out/published-development"
bash reproduce/build_scene.sh "$out/photo-scene" M-RGB
bash reproduce/record_native.sh "$out/published-record" "$PWD/isaac/scene.usda" record M-RGB
```

`record_native.sh` 使用本机 Docker 镜像 `isaac-sim-5.0.0-turbovnc:local`，镜像 ID 在 `evidence/isaac5_id.txt`。它在新的录制目录写原始数据，并将编码后的 `native_clean.mp4` 和技术片放在带 `-verified/media` 后缀的相邻目录。录制某个高斯对照时，将场景参数换成 `"$PWD/isaac/M-GS-old/scene.usda"` 或 `"$PWD/isaac/M-GS-new/scene.usda"`，第四参数使用同名标签。相机计划读取已冻结的 `run_001/film/formal`，哈希见 `evidence/film_metrics.json`。

运行重建时使用 `fly2twin_work/environment/native/bin/python`。训练采用已安装的 gsplat 和 fused-SSIM，依赖清单见 `training_environment.txt`。TSDF 光线求交与 CPU 数据准备使用 `s20_work/method_baselines/environments/pgsr_r0/bin/python`。完整输入帧和相机约定位于 `fly2twin_work/phase2_20261201/m6_public_rgbd_01/survey`。历史 T3 完整模型位于 `fly2twin_work/phase9_completion_20261211/t3_fit_001/export`。

重建缓存的命令和各个配对臂的训练参数在工作树 `scripts/phase10/training/README.md`。已查看的历史 91 帧和开发 91 帧可用于评价。最终 48 帧的使用由 `evidence/decision_lock.json` 记录。该文件保存冻结的模型、表示和评价源码哈希。

从 `evidence/frame_manifest.csv` 选择一个 tick，可找到同次仿真的无损 PNG、SHA-256、车身位姿、轮关节状态和实际 Hydra 相机矩阵。`evidence/artifact_manifest.json` 列出包内各文件及外部检查点的实际位置与哈希。


## 独立复查与交付打包

下列命令在原服务器工作树根目录执行。沿用前面设定的 `out`。第一条需要先启动上面的 HTTP 服务，使用软件 WebGL，并在审查目录建新子目录。第二条以训练侧实测网格、既有三组纹理和布局为输入重新计算接缝，只写一个临时结果。USD Python 依赖使用 `run_001/display/usd_python` 内的 usd-core 25.11。

```bash
bash scripts/phase10/audit/verify_native.sh http://127.0.0.1:8100/
source scripts/phase10/reproduce/common.sh
CUDA_VISIBLE_DEVICES='' "$phase10_cpu" -m scripts.phase10.delivery.seams \
  "$phase10_run/display" "$phase10_survey/registered_rgbd_tsdf.ply" "$out/seams.json"
```

`evidence/decision_lock.json` 和 `evidence/blind_scores.json` 分别为模型签封和一次性保留机位复核结果。常规评价脚本仅打开两个已知开发集。交付包中包含三组原生影片、完整模型、独立审查结果和运行依赖清单。训练及 Isaac 重录仍依赖服务器上的数据、环境、历史场景和仓库源码。
