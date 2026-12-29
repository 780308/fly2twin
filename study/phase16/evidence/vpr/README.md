# hloc NetVLAD 地点检索

## 版本与使用范围

- 首选 `VGG16-NetVLAD-Pitts30K`，启用官方 PCA 白化。固定 hloc 提交 `d61b6428484848b501c59c39b903a0fd9552b4bf`。候选顺序在本轮定位成绩可见前固定。只有官方权重无法取得或兼容性无法恢复时才检查 OpenIBL。[固定版项目](https://github.com/cvg/Hierarchical-Localization/tree/d61b6428484848b501c59c39b903a0fd9552b4bf)
- hloc 代码为 Apache-2.0。原 NetVLAD 实现发布于 MIT 许可下。模型来自 hloc 指定的 ETH Zurich 导出文件，原论文项目页也公开了在 Pittsburgh 训练的 VGG16 + NetVLAD + whitening 模型。单独的模型再分发条款未确认，本轮仅在服务器留存并用于项目内部评估。[hloc 许可](https://github.com/cvg/Hierarchical-Localization/blob/d61b6428484848b501c59c39b903a0fd9552b4bf/LICENSE) · [原实现许可](https://github.com/Relja/netvlad/blob/master/LICENCE) · [原论文项目页](https://www.di.ens.fr/willow/research/netvlad/) · [hloc 权重](https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat)
- Pitts30K 对应室外 Pittsburgh Google Street View Time Machine，论文用不同时期的街景和弱监督排序训练地点描述子。本轮是低位机器人在室内渲染和重建图库上的迁移，单模型结果只支持这一组对比。[NetVLAD 论文](https://arxiv.org/abs/1511.07247)
- 官方文件 554,551,295 字节，SHA‑256 `a67d9d897d3b7942f206478e3a22a4c4c9653172ae2447041d35f6cb278fdc67`。网络限速导致前两次下载估计无法在原超时内完成，保留已下载的连续部分和分段字节，再校验 `206 Content-Range` 与相同 ETag `"210dc7ff-5c43ebd26b400"` 断点补齐。服务器回执为 `$R/operations/vpr_pitts30k_resume_003`，两次主动中断分别记录在 `vpr_pitts30k_download_001` 与 `vpr_pitts30k_ranges_002`。

## 实际迁移

1. `ImageDataset.__getitem__` 把 OpenCV 读出的 BGR 转为 RGB，最长边仅在超过 1024 px 时缩小，转 float32 CHW 后除以 255。本轮固定 640×480，像素在输入匿名 NPY 时已是 RGB，适配器复用同一数值预处理。[官方提取入口](https://github.com/cvg/Hierarchical-Localization/blob/d61b6428484848b501c59c39b903a0fd9552b4bf/hloc/extract_features.py)
2. 原样调用 `NetVLAD`。内部把输入还原到 0–255 并减去 MATLAB 权重自带的 RGB 均值。VGG16 截到最后一个卷积，局部 512 维特征按通道归一化，用 64 簇对残差作软分配和聚合，得到 32,768 维。白化降到 4,096 维后再做 L2 归一化。[官方模型](https://github.com/cvg/Hierarchical-Localization/blob/d61b6428484848b501c59c39b903a0fd9552b4bf/hloc/extractors/netvlad.py)
3. 适配器 `torch.einsum` 和官方使用同一个点积公式，单位范数使点积等于余弦。官方按同文件名排除自身，以 `min_score=0` 去掉负分后用 `torch.topk`，平局没有稳定 ID 顺序保证，且有效候选不足时会少于 K。项目工人返回未排序完整矩阵，主调用端对冻结的有效机位集合做稳定排序并取五个，保留负分可用候选与输入逆映射。[官方检索入口](https://github.com/cvg/Hierarchical-Localization/blob/d61b6428484848b501c59c39b903a0fd9552b4bf/hloc/pairs_from_retrieval.py)

## 运行结果

服务器 `operations/vpr_calibration_001` 退出码为 0。八张标定图作图库，三张同图查询用于检查自身与 ID。原序及改名乱序各跑一次，官方与工人的 4096 维描述子最大绝对差均为 0，`3×8` 余弦矩阵最大绝对差均为 0。应用官方同名与最低分条件后，两次各 15/15 个 Top‑5 条目按位相同。乱序逆映射后，矩阵、查询描述子和图库描述子最大绝对差均为 0。描述子 L2 范数最大偏差为 `1.19e-7`。合成数值小样在排除同名和两个负分后官方只保留 3 项，项目全候选排序仍取 5 项。工人文件访问日志显示读取挂载的模型，未出现图库路径、IPv4 或 IPv6 套接字。[标定回执](calibration_001.json)

| 四线程 CPU | 原序 | 改名乱序 |
| --- | ---: | ---: |
| 模型装载，秒 | 4.045 | 4.065 |
| 8 张图库提特征，秒 | 3.489 | 3.516 |
| 3 张查询提特征，秒 | 1.286 | 1.282 |
| `3×8` 余弦矩阵，毫秒 | 0.576 | 0.616 |
| 进程峰值 RSS，GiB | 2.229 | 2.228 |
| 峰值显存，MiB | 0 | 0 |

这是 hloc 的官方描述子和配对组件验证，定位成效由大厅实验另行评分。文件访问记录、官方 H5、完整命令和二进制输出位于服务器 `$R/external/vpr_d61b642/calibration_001/{original,permuted}`，发放范围限这八张授权校准 RGB。权重和图片留在服务器。

## 复核入口

**待恢复时使用。** 已执行的作业是 `vpr_calibration_001`。下列命令使用不同的新目录 `calibration_recheck_001`，运行官方 hloc 提取和配对入口及匿名工人，使用仅供校准的 8 张高位 RGB，分别执行原命名原顺序和改名打乱两遍。官方 H5 使用 float32。一轮依据官方 CLI 的自身排除与分数条件对比其 Top-5，另一项比较在逆置换后仍与输入顺序对应的完整分数矩阵及描述子。独立的数值小样检查平局、负分、零分及不足五项的行为。

```bash
P=/home/dongxianghong/projects
R="$P/fly2twin_work/phase16_localization_retrieval"
PYROOT="$P/s20_work/method_baselines/environments/p1_3dgs"
SRC="$R/external/vpr_d61b642/hloc-src"
TOOL="$R/tools/vpr"
MAT="$R/external/vpr_d61b642/torch/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat"
cd "$P/fly2twin_phase16_20261229"
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$SRC:$TOOL/h5py-3.13.0:$TOOL/pycolmap-4.2.1" \
  "$R/job" vpr_calibration_recheck_001 "$PYROOT/bin/python" -B -m scripts.phase16.vpr_check \
  --calibration-rgb "$P/fly2twin_work/phase15_task_real2sim/room/prep_001/capture_001/H/rgb" \
  --output "$R/external/vpr_d61b642/calibration_recheck_001" --python-root "$PYROOT" \
  --hloc-root "$SRC" --tools "$TOOL" --checkpoint "$MAT"
```

匿名工人沿用现有只读 Python 根挂载到 `/opt/python`，另外只读挂载 hloc 的 `hloc/` 到 `/deps/hloc`，官方 `.mat` 到 `/model/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat`，以及 [vpr.py](../../../../scripts/phase16/vpr.py) 到 `/code/entry.py`。设 `PYTHONPATH=/deps`、`TORCH_HOME=/model`、`CUDA_VISIBLE_DEVICES=`，用 `bwrap --unshare-all` 启动 `/opt/python/bin/python -B /code/entry.py`。官方 CLI 小样才需隔离的 `h5py==3.13.0`、`pycolmap==4.2.1`，实际工人使用现有 Python 3.11.16、Torch 2.7.0+cu128、torchvision 0.22.0+cu128、NumPy 1.26.4 及 SciPy 1.15.3。工人固定使用四个 CPU 线程，CUDA 不可见。

**仅供恢复，未按此简版重新下载。** 若只需恢复已发布的权重，在网络可用的服务器进程执行下列命令，再把正式文件挂载给工人。原链接或字节有变化时保留旧版本记录。

```bash
test ! -e "$MAT" || exit 1
mkdir -p "$(dirname "$MAT")"
curl -fLSs --continue-at - --output "$MAT.part" \
  https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat
printf '%s  %s\n' a67d9d897d3b7942f206478e3a22a4c4c9653172ae2447041d35f6cb278fdc67 "$MAT.part" | sha256sum --check - &&
  mv "$MAT.part" "$MAT"
```
