# Truck 图像前端与原始视频

B 从 INRIA 处理包重新估计相机。输入 JPEG 已经是公开处理后的针孔像素网格，因此在分支 `recon.video.sfm` 加入共享 `PINHOLE` 模型，保留 RGB 原文件。SIFT 可以内部缩小图像，pycolmap 会把观测记录回源图网格。A、B 均允许全部 RGB 参与 SfM，训练深度与颜色只使用冻结训练帧。B 的开发集评分描述在重估的固定相机上渲染这些相同像素的效果；相机、稀疏几何以及与其关联的深度尺度都可能变化。

C 从官方视频的解码展示时间戳建立时间轴。每帧先缩小灰度图并计算拉普拉斯方差，再取各等时长区间的最清晰帧。候选编号、PTS、时间基、区间、清晰度和入选标记在抽帧目录的 `candidates.csv`。分支 FFmpeg 提取器按已确定的源帧号输出 JPEG。每八张选取序列中第八张进入开发集。SfM 使用共享 `SIMPLE_RADIAL` 镜头模型，COLMAP 用实际估计的畸变重采样 RGB 和稀疏模型。C 与 A/B 分开报告；当前逐帧评分协议不假设相同视频源帧身份或相同像素网格。

模型导出沿用 COLMAP 的右、下、前相机轴。磁盘工作相机用整数像素中心，`source_to_work.json` 记录工作坐标相对于独立源模型的相似变换。训练相机观测到的稀疏点正 camera-z 中位数映射为 2.0；具体分位数、融合范围内比例和可用邻居数由适配器逐路记录。该单位由本场景的数值尺度定义。A/B 比较相机时只用训练相机中心拟合定向 Sim(3)，另行报告开发相机的中心与旋转差。

前十张实际输入从车辆侧后方逐步走向侧面。首帧和第十帧可同时辨认车厢木板、轮胎辐条和地面圆井盖，近车轮相对背景明显移动。树冠亮斑和路边栏杆在背景占据较多区域。仅这段的相机恢复无法证明车头、另一侧和绕行闭合，因此全程仍使用原始序列分母。

## 注册后的三处翻转

![同一坐标下的相机路径、相邻朝向变化和三处跳变的真实照片](../../../fly2twin_work/truck/frontend_comparison.png)

图中黑方块是第一帧，叉是最后一帧。三幅轨迹图采用 A 的同一投影平面和同一范围。B 中横跨场景的三条深色线对应底部三对真实照片。相邻照片中车厢或车头连续移动，而 B 的相机突然转向车辆另一侧。

| 量 | A 公开相机 | B 全局求解 | D 同库增量求解 |
|---|---:|---:|---:|
| RGB 文件、注册相机 | 251、251 | 251、251 | 251、251 |
| 训练 / 开发 | 220 / 31 | 220 / 31 | 220 / 31 |
| 稀疏点 | 136,029 | 38,413 | 36,473 |
| 光轴转角 69→70 | 2.25° | 148.55° | 2.24° |
| 光轴转角 109→110 | 9.88° | 169.03° | 9.86° |
| 光轴转角 226→227 | 9.38° | 152.73° | 9.37° |
| 训练观测重投影中位 / P90，px | 0.335 / 0.866 | 0.358 / 0.997 | 0.371 / 1.074 |
| 焦距 fx / fy，px | 581.925 / 578.670 | 582.356 / 577.515 | 582.314 / 577.714 |
| 源到工作比例 | 0.70293 | 0.59840 | 0.69993 |
| 有效训练稀疏 z 落在 0.3–4 的比例 | 70.14% | 67.76% | 70.53% |

B 于 CPU 用 83.93 秒完成。其匹配库含 1,873 个双视图几何记录，其中 1,143 对至少各有 15 个内点。对每段独立拟合 Sim(3)，B 与 A 的相机中心中位差仅 0.001–0.005 个工作单位，说明局部图像可互相解释。对完整训练轨迹拟合**一个** Sim(3) 时，B 的开发相机中心残差中位和 P90 为 1.528、3.479，朝向残差中位和 P90 为 14.17°、166.15°。这解释了局部重投影与全局轨迹检查为何给出不同判断。

D 复制 B 完成几何验证的匹配数据库，启动前两份 SQLite 的 SHA-256 一致，均为 `f9f3bce22e5f60344163f53a48d405ae1138c8841407520ce0f0c16855df555e`。在相同图集、同一验证后约束、同样的固定主点下换成增量式映射，耗时 42.91 秒。其开发相机中心中位和 P90 差降至 0.00149、0.00256 工作单位，朝向差为 0.0449°、0.0704°。三个分支都接受了独立的源观测抽查，每路 11 台相机、880 个观测，重算投影与 pycolmap 的最大差均小于 1.4e−12 px。A 也是 SfM 估计；D 与 A 接近表示这两次重建相互一致。

### 在服务器重现

在 `/home/dongxianghong/projects/fly2twin_truck` 运行。已完成的模型保存在 `$TRUCK_WORK/B_sfm/shared`、`$TRUCK_WORK/D_sfm/shared`；用新的 run 和 prepared 目录重跑，以保留本轮实际产物。完整工作相机、选择和源/work 变换位于 `$FLY2TWIN_WORK/data/prepared/{A,B,D}`。若只是复核，直接执行最后一条命令即可。

```bash
source scripts/truck/env.sh
data="$FLY2TWIN_WORK/data"
python -m scripts.truck.frontend --route B --images "$data/sources/truck_3dgs_colmap/images" \
  --run "$TRUCK_WORK/B_sfm_repeat" --reference "$data/prepared/A" --prepared "$data/prepared/B_repeat"
python -m scripts.truck.frontend --route D --images "$data/sources/truck_3dgs_colmap/images" \
  --database-from "$TRUCK_WORK/B_sfm_repeat/database.db" --run "$TRUCK_WORK/D_sfm_repeat" \
  --reference "$data/prepared/A" --prepared "$data/prepared/D_repeat"
python -m scripts.truck.frontend_review "$data/prepared/D" "$TRUCK_WORK/D_review"
```

### 原片来源与恢复条件

官方下载端部分范围提供 MP4 字节；其他范围返回 HTTP 200 HTML、标题为 `Google Drive - Quota exceeded`。观察到的部分响应无法拼成符合官方 MD5 的完整文件。已检查的 Hugging Face 和 Kaggle 镜像提供采样 JPG、COLMAP 或激光材料；HyperAI 目录列出测试场景视频但未收录 Truck。官方 ZIP 组链接的作者说明指向采样图，Niantic ACE0 的脚本要求用户另备训练视频。当前完整原片应为 **2,957,849,084 字节，MD5 ece8864881d81c4250121036b812d43b**。通过校验后，将其放置到 `$data/sources/truck_tnt_raw/Truck.mp4`，再运行下列条件命令。PyAV 16.1 和本分支 FFmpeg 在本机已用可变帧率测试片走通 PTS、选帧和 JPEG 写入。该软件验证独立于 Truck C 的真实状态。[官网](https://www.tanksandtemples.org/download/) · [作者的采样图链接说明](https://github.com/isl-org/TanksAndTemples/issues/35) · [ACE0 的数据准备](https://github.com/nianticlabs/acezero/blob/main/datasets/setup_t2.py)

```bash
source scripts/truck/env.sh
data="$FLY2TWIN_WORK/data"
export PYTHONPATH="$FLY2TWIN_WORK/environment/truck/video_av:$PYTHONPATH"
python -m scripts.truck.frontend_video --video "$data/sources/truck_tnt_raw/Truck.mp4" \
  --expected-md5 ece8864881d81c4250121036b812d43b --out "$TRUCK_WORK/C_extract" \
  --bins 251 --long-edge 1280 --scan-width 384
python -m scripts.truck.frontend --route C --images "$TRUCK_WORK/C_extract/frames_sfm" \
  --timestamps "$TRUCK_WORK/C_extract/timestamps.json" --run "$TRUCK_WORK/C_sfm" \
  --prepared "$data/prepared/C"
```

## 官方采样图补充组 C-stills

251 张 1920×1080 采样 JPEG 逐成员 CRC 通过。它们按文件顺序使用；准备清单和独立帧表的 `source_frame_index`、`source_pts` 251 行全部为空。采样图的官网映射在数据来源目录单独保存。全局求解 56.56 秒得到单模型 251/251 注册、37,754 个点，保持 220 训练和 31 开发。相邻视角全部通过同样的方向/位移跳变检查。按已验证的同名采样身份，将训练相机中心拟合到 A 时，开发中心残差中位 0.00330、P90 0.00592 个 A 工作单位，朝向差中位 0.0956°、P90 0.1492°。

原相机为 SIMPLE_RADIAL，焦距 1160.090 px，径向系数 −0.0303504。COLMAP 给出去畸变后 1961×1086 网格，整数像素中心内参为 fx=fy=1160.090、cx=980.0、cy=542.5。对所有 2,129,646 个新像素逐点反算原图坐标，x 范围 1.226–1918.774，y 范围 1.101–1078.899，均在原始像素中心范围 [0.5,1919.5] × [0.5,1079.5] 内。所有像素均有完整的四邻双线性支持，抽查与 pycolmap 径向投影最大差 4.55e−13 px。另扫描 251 张去畸变图的全部 1,528,590 个最外圈像素，纯黑观测为 0；三个通道都不超过 3 的暗像素有 81 个，各帧共有的暗位置为 0。因此 640×354 评价保留全部 226,560 个像素与 216,720 个 SSIM 有效中心。A/B/D 的评价格为 640×357。[逐像素支持与边缘诊断](../../../fly2twin_work/truck/C-stills_review/undistortion_domain.json) · [全源相机和新相机](../../../fly2twin_work/truck/C-stills_sfm/undistortion.json)

```bash
source scripts/truck/env.sh
data="$FLY2TWIN_WORK/data"
python -m scripts.truck.frontend --route C-stills --images "$data/sources/truck_tnt_samples/images" \
  --run "$TRUCK_WORK/C-stills_sfm_repeat" --prepared "$data/prepared/C-stills_repeat"
python -m scripts.truck.frontend_domain "$TRUCK_WORK/C-stills_sfm" "$data/prepared/C-stills" "$TRUCK_WORK/C-stills_review"
```

在 DA3 的独立 15k 对照中，全量 PNG 与逐帧浮点评分的独立 PSNR 对比最大误差低于 0.002 dB，SSIM 另用 SciPy 的 11 点可分离高斯卷积逐通道重算。A 的浏览器高质量视图实取 12,741,475 字节、526,074 个高斯的 SPZ，SHA-256 与导出记录相同。在软件 WebGL 和固定高质量下，按 W 后相机实测移动 0.07898 个工作单位，前后截图平均绝对通道差为 24.44/255。两张截图分别可见车头及相机前移后的变化。[浏览器检查](../../../fly2twin_work/truck/A_review_da3/browser-checked/browser.json) · [初始渲染](../../../fly2twin_work/truck/A_review_da3/browser-checked/reference.png) · [前移渲染](../../../fly2twin_work/truck/A_review_da3/browser-checked/forward.png)

正式 VGGT-1B 检查点、逐图独立评分、E 的同帧失败和漫游定位，见[外观与展示验收](closure.md)。
