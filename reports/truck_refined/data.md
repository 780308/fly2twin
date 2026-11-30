# Truck 输入、相机与尺度

本轮输入位于同级的 [fly2twin_work/data](../../../fly2twin_work/data)。下载身份和验收见 [dataset_sources.json](../../../fly2twin_work/data/dataset_sources.json) 和 [data_inventory.json](../../../fly2twin_work/data/data_inventory.json)。Inria 处理包、Tanks and Temples 官网采样图、原视频是三套输入版本。 [3DGS 作者仓库](https://github.com/graphdeco-inria/gaussian-splatting) · [Tanks and Temples 下载页](https://www.tanksandtemples.org/download/)

## A 的输入

Inria 全包 682,628,995 B，ZIP 的 1,072 个成员全部通过 CRC，SHA-256 为 `816e62f22a161abbfe841d2a6b10cdf036e297c9fa289b3bfeee9c6ec526d7e1`。Truck 目录有 251 张 979×546 RGB JPEG，pycolmap 4.2.0 成功注册 251/251 张图，图像名及相机 ID 与模型逐项对应。相机模型为 PINHOLE，原校准网格为 1957×1091，含 136,029 个有限稀疏点。按递增文件名定义帧 ID 1–251，索引 `7::8` 固定为 31 张开发留出，其余 220 张训练。公开 SfM 使用了 251 张图，留出约束适用于后续 RGB 监督。时间戳只用于表达采集顺序。完整记录保存于 [帧表](../../../fly2twin_work/data/prepared/A/frame_map.csv)、[划分](../../../fly2twin_work/data/prepared/A/selection.json) 和 [相机重投影](../../../fly2twin_work/data/prepared/A/observation_reprojection.json)。

[采集接触表](../../../fly2twin_work/data/prepared/A/contact_sheet.jpg) 可见相机反复经过车头、车尾和两侧，近处经过货斗和车头时，车辆会超出取景范围。[轨迹与局部稀疏点](../../../fly2twin_work/data/prepared/A/camera_trajectory.png) 用俯视和侧视两张数值图展示视角覆盖，图内的裁剪只用于显示相机附近区域。[首帧叠图](../../../fly2twin_work/data/prepared/A/reprojection/000001.jpg) 和 [中段叠图](../../../fly2twin_work/data/prepared/A/reprojection/000084.jpg) 中黄色圈是训练图上源 COLMAP 的已观测特征，青色点是对应稀疏点的投影。 [训练图 P90 误差最高样本](../../../fly2twin_work/data/prepared/A/reprojection/000143.jpg)

COLMAP 的图像中心坐标从 0.5 起算，Fly2Twin 图像网格从整数 0 起算。对于 A 的已去畸变 JPEG，以实际宽高比对 COLMAP 坐标乘以 `979/1957` 和 `546/1091`，再减 0.5，以得到对应图像的整数像素中心。适配后的焦距为 `[581.9246, 578.6701]` 像素，主点为 `[489.0, 272.5]` 像素，图像保持原字节。输出 `c2w` 的相机局部轴为右、下、前。对训练视图的 946,599 个稀疏观测，重投影误差中位数为 0.3353 像素，P90 为 0.8658 像素。适配重投影和依同一网格变换后的 pycolmap 投影最大差为 3.41×10⁻¹³ 像素。 [COLMAP 模型格式](https://colmap.github.io/format.html)

## 单位与融合窗口

训练相机实际观测的正向 camera-z 中位数为 2.8453 源单位，故工作比例取 `2.0 / 2.84525029448 = 0.70292585643`。以训练相机中心分量中位数 `[-0.363060, 0.061998, -0.674330]` 为平移参考，对相机中心和稀疏点共同应用 `P_work = 0.70292585643 × (P_sfm − center)`，保留每台相机的旋转和 K。该规则使用工作单位。训练归一化由后半程另行记录。 [源与工作坐标变换](../../../fly2twin_work/data/prepared/A/source_to_work.json)

70.14% 的实际训练稀疏观测落在 `0.3 < camera-z < 4.0` 内，1.5 个工作单位半径内各训练相机的其他相机数中位数为 41，范围为 16–62。稀疏观测的深度 P90 为 15.24 个工作单位，接近相机的车辆和地面与远景背景应结合后续稠密深度过滤统计来判断。稀疏观测比例描述输入中实际匹配的深度分布。

## 复现相机输入

以下命令在 Truck 工作树根目录执行。

```bash
work=../fly2twin_work
native="$work/environment/native/bin/python"
NO_PROXY=repo-sam.inria.fr python3 scripts/truck/input_download.py \
  --directory "$work/data/downloads" \
  --early-truck "$work/data/sources/truck_3dgs_colmap" \
  --workers 32 --chunk-mib 16 tandt_db.zip
OPENBLAS_NUM_THREADS=2 "$native" scripts/truck/input_prepare.py --version A \
  --images "$work/data/sources/truck_3dgs_colmap/images" \
  --model "$work/data/sources/truck_3dgs_colmap/sparse/0" \
  --output "$work/data/prepared/A"
../s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/python \
  scripts/truck/input_plot.py "$work/data/prepared/A"
```

B 输入使用同一 JPG 集及重新估计的针孔 COLMAP 模型。在相同的命令中使用 `--version B`、B 的模型路径、独立的输出路径和 `--selection "$work/data/prepared/A/selection.json"`。严格核对图像名和同一分母。采用官方视频的 C 在前端抽帧并求出去畸变针孔模型后，传入 `--version C --timestamps <前端源帧 manifest>`，照片与模型应使用相同文件名，保留源帧号、PTS 和时间基。B/C 对自己的训练观察重新执行同一工作尺度规则。

## 官网采样图与原视频映射

官网采样集含 251 张 1920×1080 RGB JPEG。152 张从公开归档的已下载区间解出，99 张由独立公开镜像补齐。251 张均校验了归档中央目录的逐图 CRC，并完成实际解码。C-stills 使用这套采样图进行静态补充实验。 [采样图帧表](../../../fly2twin_work/data/sources/truck_tnt_samples/frame_map.csv) · [采样图接触表](../../../fly2twin_work/data/sources/truck_tnt_samples/contact_sheet.jpg) · [全归档副本](https://huggingface.co/datasets/hongliu6/tanks_and_temples/blob/409db30ec4f24d18a856bbbd3b0fc0b28e0f9f53/Truck.zip) · [逐图副本](https://www.kaggle.com/datasets/baihengli/truck-in-tanks-and-temples)

完整的 `Truck.zip` 为 380,210,369 B，归档的 251 个 CRC 全通过。SHA-256 `9ae9ebe88c23f10e02e1abdb2a85f6bd7d4d59fad6b549685f7cbcc872439cc2` 与固定发布版本一致。对原 Google Drive 传输已取得的 20,971,520 字节，从归档偏移 276,824,064 开始逐字节比对通过。本地 MD5 为 `0ceab344da71b7173d26c972b7c37773`。旧官方图像 MD5 列表要求登录，旧 GCS 清单缺 Truck 项。 [采样 ZIP 校验](../../../fly2twin_work/data/downloads/Truck.zip.verification.json) · [片段对照](../../../fly2twin_work/data/dataset_sources.json)

官网网页给出通用的 `floor(I × 29.97)` 采样说明。实际 Truck 参考映射记录 251 张采样图与 7,494 张完整视频帧，244 个采样索引与通用公式有差异。差异从索引 7 开始，最后一个映射为 7464，较通用公式小 28 帧。关联官方采样图和新抽帧应优先按 Truck 的映射核对，并使用原视频实际解码 PTS 与画面继续验收。A 的顺序占位时间没有视频同步含义。 [Tanks and Temples 下载页](https://www.tanksandtemples.org/download/)

从公开副本取得的参考 LOG 含 251 条相机记录，首末索引为 0 和 250。逐图用 SIFT 配对、单应性 RANSAC 和中央区域的灰度核对确认全部 251 对样图。单应性内点为 507–1,076，中央区域灰度相关系数为 0.940–0.988，按 0–255 取值的灰度绝对差中位数为 1–4。A 帧号 `N` 对应参考 LOG 的零基记录 `N−1`。相似变换拟合可使用其中 220 个训练锚点。 [训练锚点 CSV](../../../fly2twin_work/data/prepared/A/official_reference_pairs.csv) · [逐帧视觉证据](../../../fly2twin_work/data/prepared/A/official_reference_evidence.json)

官网 Drive 提供了 Truck 视频的有效 MP4 文件头、长度 2,957,849,084 B，以及校验清单中的 MD5 `ece8864881d81c4250121036b812d43b`。本服务器上部分范围请求返回 HTTP 200 的 `Google Drive - Quota exceeded` 页面。旧 GCS 源的视频、部分图像与真值文件从本服务器返回 HTTP 403 `AccessDenied`。旧 GCS 下的校验列表可以下载，其条目到 Train 为止。已有 81,894,226 字节范围片段保留用于续传。19:05 上海时间复查缺失区间的 64 KiB 数据，再次收到相同配额页。原视频的完整 MD5、PTS 和 FFmpeg 解码检验仍待原片到齐。[末次缺失区间请求](../../../fly2twin_work/data/video-resume-last-probe.json) [官网下载说明](https://www.tanksandtemples.org/download/) · [官方旧下载器](https://raw.githubusercontent.com/IntelVCL/TanksAndTemples/master/python_toolbox/download_t2_dataset.py)

```bash
work=../fly2twin_work
bins=../s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin
"$work/environment/native/bin/python" scripts/truck/input_verify.py \
  --data "$work/data" --ffmpeg "$bins/ffmpeg" --ffprobe "$bins/ffprobe"
```

得到本地完整视频时，可将原文件放到 `fly2twin_work/data/downloads/Truck.mp4`，离线验证长度、文件签名和官网 MD5，再运行上述数据验收命令。

```bash
python3 scripts/truck/input_download.py --directory ../fly2twin_work/data/downloads \
  --verify-local Truck.mp4
```

## 真值与官网参考坐标

`Truck_trans.txt` 为官方参考重建到激光 GT 坐标的相似变换，尺度分量为 1.312523。`Truck.json` 为 GT 坐标中的 Z 轴多边形裁剪体。本轮先把对应的官方参考相机中心变换到 GT 坐标，再用已确认的训练相机对应拟合工作坐标到 GT 的初始 Sim(3)。官网评估工具对长度超过 1,600 帧的完整视频轨迹读取 `Truck_mapping_reference.txt` 来重采样。对官网采样图轨迹，官方工具按序配对。 [官网评价入口](https://github.com/isl-org/TanksAndTemples/blob/master/python_toolbox/evaluation/run.py) · [轨迹配对实现](https://github.com/isl-org/TanksAndTemples/blob/master/python_toolbox/evaluation/registration.py)

通过两个公开副本交叉验收参考文件。Kaggle 提供单文件，镜像的 `trainingdata.zip` 与官网总包均报告 6,253,118,539 字节。读取镜像 ZIP64 中央目录可取得 Truck 六个成员的长度和 CRC，记录于 [成员清单](../../../fly2twin_work/data/downloads/truck_gt_bundle_member_manifest.json)。裁剪 JSON 和变换 TXT 另与官网直接下载及 Kaggle 版本逐字节吻合。 [官网训练数据包](https://drive.google.com/file/d/1UoKPiUUsKa0AVHFOrnMRhc5hFngjkE-t/view) · [逐文件副本](https://www.kaggle.com/datasets/mindflayer116/tanks-and-temples-training-data) · [归档副本](https://huggingface.co/datasets/ZipW/Training_TNT/blob/main/trainingdata.zip)

两套 PLY 读取了完整顶点表，XYZ 均为有限值。激光真值 `Truck.ply` 有 8,071,886 点，参考 COLMAP PLY 有 6,150,855 点。两者均通过 GCS 对象提供的 MD5 和独立归档成员的 CRC。六项数据和参考文件均按成员清单复核通过。 [真值目录](../../../fly2twin_work/data/sources/truck_tnt_gt) · [数据指纹和点数](../../../fly2twin_work/data/dataset_sources.json)

本轮训练和开发相机分别通过 0.2 m 残差 P90 门限后，融合点云按 5 mm 体素、2.5 mm 体素、均匀抽样依次做三阶段相似 ICP。三个阶段的匹配上限为 0.4 m、0.1 m、0.01 m，每阶段最多 20 次。最终评分使用官网裁剪后的 2.5 mm 体素点云。精确率分母是预测体素代表点数，召回率分母是激光体素代表点数，两向均以最近邻距离严格小于 5 mm 为命中。 [本轮评价实现](../../scripts/truck/geometry_score.py)

在 A·DA3 的融合点云上，精确率为 11,625/136,114，召回率为 73,182/6,251,918。A 的静态网格诊断使用同一次融合评分的固定 Sim(3)，按随机种子 42 从网格均匀抽样 2,000,000 个表面点并直接评分。裁剪和体素化后，精确率为 129,745/865,229，召回率为 565,694/6,251,918，F-score 为 0.1129。该结果针对抽样后的静态表面在扫描裁剪区域内的匹配。 [A 点云分数](../../../fly2twin_work/truck/A/laser/da3/summary.json) · [A 网格诊断](../../../fly2twin_work/truck/A/laser/da3-mesh/summary.json)

下列命令重查归档 CRC 并取得逐文件公开副本。数据目录内的库存记录保留了官网链接、实际镜像、传输校验与中间阻塞。

```bash
work=../fly2twin_work
python3 scripts/truck/input_archive_members.py "$work/data/downloads/truck_gt_bundle_member_manifest.json"
for name in Truck.ply Truck_COLMAP.ply Truck_COLMAP_SfM.log Truck_mapping_reference.txt; do
  NO_PROXY=www.kaggle.com,storage.googleapis.com python3 scripts/truck/input_download.py \
    --directory "$work/data/downloads" --workers 18 --chunk-mib 24 \
    --source-url "https://www.kaggle.com/api/v1/datasets/download/mindflayer116/tanks-and-temples-training-data/Truck%2F$name" \
    "$name"
done
```
