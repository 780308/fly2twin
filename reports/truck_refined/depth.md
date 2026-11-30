# Truck 深度、尺度与融合

公开原版 **VGGT-1B** 已通过官方整文件 SHA-256 校验，A 的 4 帧及完整 16 帧实拍窗口均已产生深度和点云，A、B、D、C-stills 各完成 220 张训练图的正式融合。S20 迁移 F 的 80 张训练图也已完成。**Depth Anything 3 Nested Giant Large 1.1** 的替代结果已保留，用于比较同一输入下的深度来源。冻结 VGGT-Omega 的指定权重仍需要访问权限。 [原版 VGGT 官方源码](https://github.com/facebookresearch/vggt) · [DA3 官方模型页](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) · [Omega 官方模型页](https://huggingface.co/facebook/VGGT-Omega)

## 原版 VGGT-1B 正式结果

产物路径相对同级 `fly2twin_work/`。所有融合深度和点坐标使用任意 SfM 工作单位，深度缓存的 `depth_m.npy` 沿用训练接口文件名。表中显存是 PyTorch CUDA 峰值分配，耗时是前向之和。

| 输入 | 训练深度 | 窗口数、深度网格 | 前向及峰值 | 多视图通过／候选 | 融合点数 | 产物 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| A 四帧实拍 | 4/220 | 1，518×294 | 0.32 s，3,212 MiB | 72,152／75,754，95.25% | 21,932 | `truck/A/fuse/vggt-four/` |
| A 整窗 | 16/220 | 1，518×294 | 0.49 s，3,528 MiB | 281,010／285,800，98.32% | 56,868 | `truck/A/fuse/vggt-1b-window/` |
| A 处理包相机 | 220/220 | 18，518×294 | 4.93 s，3,528 MiB | 3,998,733／4,024,633，99.36% | 232,304 | `truck/A/fuse/vggt-1b/` |
| B 重估相机 | 220/220 | 18，518×294 | 核对并复用 A 原始预测 | 3,067,740／4,046,148，75.82% | 276,754 | `truck/B/fuse/vggt-1b/` |
| D 增量式重估相机 | 220/220 | 18，518×294 | 核对并复用 A 原始预测 | 4,003,102／4,029,194，99.35% | 225,802 | `truck/D/fuse/vggt-1b/` |
| C-stills 官方采样图 | 220/220 | 18，518×280 | 4.29 s，3,491 MiB | 3,833,499／3,861,444，99.28% | 206,702 | `truck/C-stills/fuse/vggt-1b/` |
| F S20 迁移 | 80/80 | 7，518×518 | 3.65 s，4,160 MiB | 703,384／803,552，87.53% | 165,153 | `truck/F/fuse/vggt-1b/` |

A 的四帧先导使用 47、49、50、51 号训练图。16 帧首窗与全量保留为不同融合目录，首窗预测在全量中按哈希复用。正式推理使用 Torch 2.7.0+cu128，518 宽的模型网格、BF16 主干、FP32 相机与深度头、2 帧一组执行深度头。A、B、D 的每份原始预测均由 A 一次 GPU 前向产生，三组各自以其准备相机求尺度、过滤和融合。四组的 31 个开发帧和 F 的 8 个开发帧均从相应模型前向排除。独立核验重读了原始窗口 NPZ、深度和有效掩码、逐帧 K、初始化坐标颜色以及导出的 PLY，记录在 `environment/truck/depth/vggt-cache-checks.json`。

原版 VGGT-1B 和 DA3 对前端差异给出相同方向的证据。B 的多视图支持从 A 的约 99% 降至 76%，D 恢复至约 99%。B 的最终体素点多于 A、D，同时通过多视图的样本更少。这组数据用跨视图支持和轨迹残差判断相机失配，体素点数受空间分布影响。

## DA3 替代路线实测

| 输入与方法 | 训练深度 | 窗口数、深度网格 | 前向及峰值 | 多视图通过／候选 | 融合点数 | 产物 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| B-pilot DA3 四帧 | 4/16 | 1，392×224 | 0.76 s，3,596 MiB | 28,666／39,509，72.56% | 11,492 | `truck/B/fuse/pilot-da3-four/` |
| B-pilot DA3 整窗 | 16/16 | 1，392×224 | 0.48 s，4,004 MiB | 154,637／158,527，97.55% | 23,711 | `truck/B/fuse/pilot-da3-full/` |
| A 处理包相机 | 220/220 | 18，392×224 | 4.11 s，4,004 MiB | 2,201,650／2,268,470，97.05% | 257,643 | `truck/A/fuse/da3/` |
| B 重估相机 | 220/220 | 18，392×224 | 3.97 s，4,004 MiB | 1,611,538／2,266,385，71.11% | 233,015 | `truck/B/fuse/da3/` |
| D 增量式重估相机 | 220/220 | 18，392×224 | 核对并复用 B 原始预测 | 2,201,703／2,268,671，97.05% | 248,202 | `truck/D/fuse/da3/` |
| C-stills 官方采样图 | 220/220 | 18，392×224 | 3.97 s，4,004 MiB | 2,178,193／2,259,171，96.42% | 234,958 | `truck/C-stills/fuse/da3/` |
| A 追加表面回访尺度修正 | 220/220 | 18，392×224 | 复用 A 原始预测 | 2,215,680／2,268,472，97.67% | 232,860 | `truck/A/fuse/da3-revisit/` |

DA3 的两个先导是独立进程，四帧前向包含首次 GPU 调用的启动开销。全量 A、B 的逐窗日志和预测在 `truck/{A,B}/depth/da3/`，总耗时另含约 10 秒模型装载以及读图、压缩和落盘。A、B、D 的 220 个逐帧 RGB 哈希和 18 个预测 NPZ 哈希全部相同，D 的 raw 深度通过同文件系统的硬链接复用，重新按 D 相机估计尺度和融合。C-stills 用独立的 1961×1086 官方采样 JPG 去畸变图和相机重跑，31 个开发槽清空。C 的官方原始视频路线受下载配额阻塞。七份缓存和 PLY 的重读核验在 `environment/truck/depth/cache-checks.json`。

## 检查深度和点云

从各运行的 `depth-fusion.png` 查看同一排的 RGB、光轴深度、模型信心图、几何过滤掩码和过滤前后点云。从 A 的第 1、84、167、251 帧可见，货厢板面、轮胎、车身与近处地坪得到支持，挡风玻璃、背景树木和细边缘仍有空洞。过滤前点云采用训练视图的抽样，比较同视角的重影与缺口时，同时参考下表的全量计数。点云的可视化可用同目录 `fused.ply` 和 `unfiltered.ply`。

| 阶段 | A 像素或点 | B 像素或点 | D 像素或点 |
| --- | ---: | ---: | ---: |
| 正深度 | 19,317,760 | 19,317,760 | 19,317,760 |
| 每帧置信度高于中位 | 9,658,604 | 9,658,604 | 9,658,604 |
| 局部深度连续 | 9,113,887 | 9,113,887 | 9,113,887 |
| 掩码内且深度在 0.3–4.0 工作单位 | 9,110,073 | 9,101,690 | 9,110,862 |
| 步长 2 后多视图一致 | 2,201,650 | 1,611,538 | 2,201,703 |
| 体素合并后 | 257,643 | 233,015 | 248,202 |

先在训练 RGB 上以 `16 首窗 / 12 新帧 / 4 重叠` 建窗。网络同时预测光轴深度、置信度、`w2c` 和当前预测网格的 K；用 (C=-R^Tt) 得到窗口相机中心。对照准备相机中的轨迹，冻结尺度求解器使用运动范围超过 0.3 工作单位的锚及重叠帧共享深度比，求每窗比例。A、B、D 的 17 条相邻边均建立。预测深度转到工作坐标后，反投影使用准备相机经过半像素缩放规则映射到深度网格的 K，相机轴为右、下、前。

A、B、D 的正尺度窗口轨迹 RMS 中位分别为 0.01195、0.01232、0.01168 工作单位，最坏分别为 0.02696、1.63110、0.02652。B 的 `K007` 覆盖 97–114 号图，拟合轨迹得到负尺度且有 179.59° 朝向差，尺度通过共享深度边连回其它锚。跨 69→70 和 226→227 的 `K004`、`K016` 最大朝向差也超过 176°。D 的最差窗口朝向差为 1.11°。相同预测下 B 的多视图支持减少，D 回到 A 的水平，指向前端相机和尺度的一致性。各窗口旋转误差、尺度和重叠帧由同目录 `scale.json` 逐窗列出。

A 的回访分支保留同一预测和相机，额外启用冻结的点到平面逐帧尺度修正。绝对对数修正中位 0.00324、最大 0.02589，候选通过率提高 0.62 个百分点，体素点数减少 24,783。在主要比较中保留原融合参数，独立几何评价用于判断这项修正的影响。

`initial.npz` 提供 `float32` 工作坐标和 `[0,1]` RGB，`fuse/cache/{depth_m.npy,good.npy,frames.npz}` 按完整 manifest 顺序排列。训练槽的 `good` 使用置信度和局部连续性，点云另过距离、邻居筛选及多视图支持。A、B、D 各 31 个开发槽经数组读回验证均为零深度和 `false` 掩码，深度窗口中也没有这些帧。输入准备相机使用了完整 RGB 执行 SfM，因此评价可解释为既有相机几何条件下的深度与 RGB 监督留出。

## 权重和恢复命令

**冻结 Omega。** `facebook/VGGT-Omega` revision `1041e80fc0e911235d3426b0a3d9a81075111a53` 的 `vggt_omega_1b_512.pt` 返回 `401 GatedRepo`，正常认证来源和合法缓存均未检出。公开元数据大小为 4,576,706,117 bytes，SHA-256 为 `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934`，证据在 `environment/truck/depth/omega-access.json`。Vendored 模块导入和 A 的真实 4 张训练图预处理已通过，网格为 `[4,3,288,512]`。有访问权限后，由获批账号登录 HF CLI，下载固定文件并执行如下命令。 [官方访问页](https://huggingface.co/facebook/VGGT-Omega) · [官方源码与 checkpoint 说明](https://github.com/facebookresearch/vggt-omega)

```bash
# 从 fly2twin_truck 仓库根目录运行
export FLY2TWIN_WORK="$PWD/../fly2twin_work"
export TRUCK_DEPTH_ENV="$FLY2TWIN_WORK/environment/truck/depth"
export PYTHONPATH="$PWD:$TRUCK_DEPTH_ENV/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
"$TRUCK_DEPTH_ENV/python/bin/huggingface-cli" whoami
"$TRUCK_DEPTH_ENV/python/bin/huggingface-cli" download facebook/VGGT-Omega vggt_omega_1b_512.pt \
  --revision 1041e80fc0e911235d3426b0a3d9a81075111a53 --local-dir "$FLY2TWIN_WORK/models"
flock "$FLY2TWIN_WORK/environment/continuation/gpu.lock" \
  "$FLY2TWIN_WORK/environment/native/bin/python" scripts/truck/depth_omega.py \
  --input "$FLY2TWIN_WORK/data/prepared/A" --output "$FLY2TWIN_WORK/truck/A/depth/omega-four" \
  --weights "$FLY2TWIN_WORK/models/vggt_omega_1b_512.pt" --pilot-four
```

四帧验证通过后，另建 `truck/A/depth/omega` 去掉 `--pilot-four`，首次可设置 `--stop-after 1` 测完整 40 帧窗口。根据实测显存选定整批窗口参数后，再运行正式窗口和 `depth_fuse.py`。

**公开原版 VGGT-1B。** 权重固定为 `860abec7937da0a4c03c41d3c269c366e82abdf9` 的 `model.safetensors`，5,026,367,224 bytes，SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。源码固定 `a288dd0f14786c93483e45524328726ab7b1b4ce`，源文件、来源和哈希在 `environment/truck/depth/vggt-original-a288dd0/_source.json`。官方 Xet CAS 在当前连接上重试失败，随后逐段验证 `Content-Range` 并按已有字节恢复 4 MiB 分片。ModelScope 直连将传输提高到约 5.4 MB/s，并与从 HF 取得的三个 512 KiB 区间逐字节验证相等。组装的 5.03 GB 文件于 2026-11-30 18:51 通过官方 SHA-256 终验，证据为 `models/vggt-1b-860abec/weights.json`。实际推理前严格检查了全部 1,797 个 checkpoint 键与形状。 [公开权重目录](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)

将 A 的真实 RGB 送入未加载权重的原版模型实例，完成 4 帧和 16 帧两次 CUDA 资源探针。518×294 网格上的形状与接口预期一致，峰值分配为 3,212 和 3,527 MiB，保留为 3,820 和 4,266 MiB。该探针只用于确认显存和执行路径，未保留深度或融合产物。证据在 `environment/truck/depth/vggt-resource-probe.json`。

```bash
source scripts/truck/env.sh
export TRUCK_DEPTH_ENV="$FLY2TWIN_WORK/environment/truck/depth"
export PYTHONPATH="$PWD:$TRUCK_DEPTH_ENV/python"
python3 scripts/truck/depth_download.py "$FLY2TWIN_WORK/models/vggt-1b-860abec" \
  --workers 16 --chunk-mib 4 --endpoint modelscope
flock "$FLY2TWIN_WORK/environment/continuation/gpu.lock" \
  "$FLY2TWIN_WORK/environment/native/bin/python" scripts/truck/depth_vggt.py \
  --input "$FLY2TWIN_WORK/data/prepared/A" --output "$FLY2TWIN_WORK/truck/A/depth/vggt-four" \
  --source "$TRUCK_DEPTH_ENV/vggt-original-a288dd0" \
  --weights "$FLY2TWIN_WORK/models/vggt-1b-860abec/model.safetensors" --pilot-four
```

全量调用使用 `--first 16 --new 12 --overlap 4` 和 `--output "$FLY2TWIN_WORK/truck/$TRUCK_GROUP/depth/vggt-1b"`。B、D 用对应输入和输出目录加 `--reuse "$FLY2TWIN_WORK/truck/A/depth/vggt-1b"` 复用 A 的原始预测。C-stills 和 F 仍需各自前向。随后以 `depth_fuse.py` 对该组 `prepared` 输入和 `depth/vggt-1b` 目录融合，正式结果写入 `fuse/vggt-1b`。

**已执行的 DA3。** 权重来自本机公开缓存，revision `b2359bdf726fb44ef62acca04d629dcf158053e7`，SHA-256 `8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c`，本地 DA3 源码 `2c21ea849ceec7b469a3e62ea0c0e270afc3281a`。先导使用 PyTorch `2.7.1+cu128`，主干 BF16，深度和相机解码器 FP32，按 2 帧分块解码。1.1 checkpoint 缺少三个不参与输出的 ray 分支仿射归一化层，适配器显式跳过，随后按 1,377 个键与形状严格装载。相机输出来自独立 `cam_dec`。DA3 的近似米制输出仍依训练相机尺度求解转为本轮工作单位。

```bash
TRUCK_DA3_ROOT="$PWD/../s20_work/vidmap_s20_pilot"
TRUCK_DA3_SNAPSHOT="$TRUCK_DA3_ROOT/cache/huggingface/hub/models--depth-anything--DA3NESTED-GIANT-LARGE-1.1/snapshots/b2359bdf726fb44ef62acca04d629dcf158053e7"
TRUCK_GROUP=A
PYTHONPATH="$PWD" flock "$FLY2TWIN_WORK/environment/continuation/gpu.lock" \
  "$TRUCK_DA3_ROOT/environment/vidmap-py310/bin/python" scripts/truck/depth_da3.py \
  --input "$FLY2TWIN_WORK/data/prepared/$TRUCK_GROUP" \
  --output "$FLY2TWIN_WORK/truck/$TRUCK_GROUP/depth/da3" --snapshot "$TRUCK_DA3_SNAPSHOT" --full
"$FLY2TWIN_WORK/environment/native/bin/python" scripts/truck/depth_fuse.py \
  --input "$FLY2TWIN_WORK/data/prepared/$TRUCK_GROUP" \
  --depth "$FLY2TWIN_WORK/truck/$TRUCK_GROUP/depth/da3" \
  --output "$FLY2TWIN_WORK/truck/$TRUCK_GROUP/fuse/da3-new"
```

16 帧先导将输入设为 `data/prepared/B-pilot` 并使用独立输出路径，4 帧先导省略 `--full`。D 历史命令在上述 DA3 调用中去掉 GPU 锁、将 `TRUCK_GROUP` 改为 `D` 并加 `--reuse "$FLY2TWIN_WORK/truck/B/depth/da3"`。核心 CPU 测试 17 项通过，另用独立读回核验图片与预测指纹、缓存形状、清空的开发槽和 PLY 顶点数。

F 的输入为 S20 的 80 张训练图和 8 张开发图，工作尺度沿用该场景的数值 ×16。适配器按最近邻缩放 80 个训练 RGB 的有效域，排除无效域参与窗口深度比、先验像素和点云采样。实际 518×518 网格有效域占 89.15%，排除了 2,329,120 个无效域深度像素。读回检查确认所有无效域在 `depth_m.npy` 和 `good.npy` 上均已清空。正式结果通过了七个窗口的权重、像素和相机检查，最大 CUDA 保留 5,210 MiB，深度缓存及初始化点云均在 `truck/F/fuse/vggt-1b/`。
