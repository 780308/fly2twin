# 跟着 Truck 走一遍重建流程

本页以 A 的公开相机为共同起点。前九步用 DA3 对照学习整条流程，末节用同批照片、原版 VGGT-1B 的实测图和检查点复查结果。以下路径中的 `$FLY2TWIN_WORK` 指大文件目录，`$TRUCK_WORK` 指它的 `truck` 子目录。

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
```

## 1．先确认照片可以组成三维观测

打开顺序接触表，从驾驶室、车斗、另一侧车身一直看到回到原侧。相邻视角需要重叠，还需要有足够的相机平移。高反光车窗、天空和树叶的细碎边缘，比车身大块表面更难稳定匹配。A 和 B 使用相同的 251 张 979×546 JPG。按顺序从第八张起每隔八张留一张作为开发图，共 31 张，其余 220 张训练。用 `frame_map.csv` 的内容哈希检查“同图”。[A 接触表](../../../fly2twin_work/data/prepared/A/contact_sheet.jpg) · [逐帧来源](../../../fly2twin_work/data/prepared/A/frame_map.csv) · [下载与 CRC 检查命令](data.md)

## 2．把输入接入实际入口

```bash
python -m recon.cli run --config configs/truck/A-intake.yaml --through pose
python -m recon.cli run --config configs/truck/B-intake.yaml --through pose
cat "$TRUCK_WORK/A/intake/latest.json"
```

内容指纹目录保存 prepare、pose 的文件。外部相机为 4×4 的 c2w，表示从相机到世界，光轴向前、图像右方为正 x、下方为正 y。像素中心采用整数约定。每帧必须和 K、位姿、源照片、划分拥有同一个 ID。更改来源图或标定后，用新的内容身份重新处理。[A 的配置](../../configs/truck/A-intake.yaml) · [A 输入验收](../../../fly2twin_work/data/prepared/A/observation_reprojection.json)

## 3．把稀疏点投回原图，然后检查一圈轨迹

公开相机文件描述的是 1957×1091 网格，发布照片是 979×546。分别按两个方向缩放，再把 COLMAP 的半像素中心换到图像索引。A 用 946,599 个训练观测验证，投影误差中位 0.335 像素。第 1、167 帧的轮廓上应当能看到观测与投影重合。B 的每张照片都有位姿，跨段相机却发生翻转。查看 B 和 D 的轨迹时，把 69/70、109/110、226/227 三个交界作为检查点。固定匹配数据、只改变映射求解器后，D 的三个翻转消失。局部误差和全局连贯性各需一项检查。[重投影 1](../../../fly2twin_work/data/prepared/A/reprojection/000001.jpg) · [重投影 167](../../../fly2twin_work/data/prepared/A/reprojection/000167.jpg) · [前端对照图](../../../fly2twin_work/truck/frontend_comparison.png) · [前端命令](frontend.md)

## 4．分清相机单位、深度单位与训练单位

A 的源相机和 SfM 点先减去训练相机中心的逐轴中位数，再乘 0.702926，将正向训练观测的中位光轴深度从 2.84525 变为 2 个工作单位。每个前馈窗口自己估计几何，需要用相机轨迹与重叠图像共同约束窗口深度比例。训练另用中心和半径归一化高斯与相机，导出时复原。检查每窗比例、相邻边残差与截断比例，坐标换算和物理米制分别记录。GT 仅参与后面的评价配准。[源与工作坐标互换](../../../fly2twin_work/data/prepared/A/source_to_work.json) · [窗口尺度图](../../../fly2twin_work/truck/teaching/A-da3/window-scales.png) · [各窗口原始数值](../../../fly2twin_work/truck/A/fuse/da3/scale.json)

## 5．检查真实深度前向

先用训练图做四帧，再跑一个完整窗口。检查输出光轴深度、置信度、有效面与输入尺寸。车斗边缘在两张相邻图中都应当可以定位；再把一张图的深度反投影到三维，投到邻图，检查同一段车身的深度能否相互支持。A 的 DA3 实际预测 18 个窗口、220 个训练视图，预测网格 392×224。31 张开发图都在深度前向之外；其缓存槽保持零和 false。照片与相机的 SfM 处理包含这些开发相机，因此评价条件是已知相机位置。[深度图与投影对照](../../../fly2twin_work/truck/A/fuse/da3/depth-fusion.png) · [可复跑的模型与命令](depth.md) · [独立读回缓存检查](../../../fly2twin_work/environment/truck/depth/cache-checks.json)

## 6．判断过滤留下了什么

先按置信度、光轴距离和局部连续性保留候选，再在近邻相机中投影检查深度一致性，最后合并同一体素的点。A 使用 0.02 个工作单位的体素得到 257,643 点，B 得到 233,015 点。两组的 RGB 与原始 DA3 窗口预测逐字节相同；B 的多视图支持率只有 71.11%，此时应先看相机。演示中按 V，在同一位置观察高斯和融合点云的轮胎、车斗、树与地面。[过滤计数与逐帧诊断](../../../fly2twin_work/truck/A/fuse/da3/report.json) · [静态点云](../../../fly2twin_work/truck/runs/A-da3-15000/export/cloud.ply)

## 7．在一条固定时间表上读懂训练

```bash
python -m scripts.truck.run_arm A da3 A-da3-15000 --lpips --video --surface
```

上面命令打开已有运行、验证身份并补做缺失阶段。新训练须用新的运行名。每个训练视图实际访问 68 或 69 次；2k、4k 和 15k 对应同一条加密与学习率时间表。高斯数在加密期增加，之后固定为 526,074；调高图像得分不一定会改善薄表面几何。对照第 48 帧，看车身前方的亮色浮团如何遮挡，而不只看平均损失。中断发生在训练时，换新运行名从相同初始化与整个冻结 schedule 重跑；现有快照可供渲染评价。[真实损失和点数](../../../fly2twin_work/truck/teaching/A-da3/training-curve.png) · [最差帧随训练变化](../../../fly2twin_work/truck/teaching/A-da3/training-progress.jpg) · [逐步记录](../../../fly2twin_work/truck/runs/A-da3-15000/train/curve.csv)

## 8．分别检查固定照片、连续运动和几何

固定相机使用 640×357、每视图 228,480 个 RGB 像素，PSNR 逐图计算后等权平均；SSIM 仅统计能容纳完整 11×11 窗的中心；LPIPS Alex 将保存的 8 位渲染对比同网格原图。三联图从左到右为原图、重建、四倍显示的误差。看视频 3.75 秒附近的快速画面变化，再看 24 秒切换到侧移轨迹后的图像和透明度。这里的像素变化只是定位复查时间，不能直接判定闪烁。激光评价先用对应训练相机求 Sim(3)，保存训练与留出残差，再进入官方裁剪体，以 5 mm 在两个方向计算最近邻命中率。缺少全局一致对应时，可先读覆盖与相机错误。[固定机位对照图](../../../fly2twin_work/truck/teaching/A-da3/fixed-views.jpg) · [连续 RGB/透明度/光轴深度](../../../fly2twin_work/truck/runs/A-da3-15000/video/diagnostic.jpg) · [Tanks and Temples 评价定义](https://www.tanksandtemples.org/tutorial/)

## 9．重开模型，并实际点击碰撞面

高斯 PLY 含每通道完整 SH3，另附浏览器量化 SH3 和彩色点云。独立进程重开 A 的完整 PLY，31 个开发视角中最大的平均 8 位通道差为 0.000189。浏览器可独立加载高斯、切换点云、拖动和跳转视频。表面入口以训练深度的多视图支持像素做 TSDF 积分，体素 0.025、截断 0.10 工作单位。先保留原网格，再去除少于 12 面的小连通分量并简化至最多 120,000 面。保存无颜色的碰撞 OBJ 和带色的 PLY。点击车身得到实际射线交点，点击天空可以观察空射线。结果适用于已重建区域的射线和静态几何查询。真实重力、车辆尺寸与机器人通行能力仍需单独测量。[完整模型](../../../fly2twin_work/truck/runs/A-da3-15000/export/gaussians.ply) · [独立重开对照](../../../fly2twin_work/truck/runs/A-da3-15000/evaluation/ply/reload.json) · [碰撞 OBJ](../../../fly2twin_work/truck/runs/A-da3-15000/surface/collision.obj) · [分区射线结果](../../../fly2twin_work/truck/runs/A-da3-15000/surface/asset.json) · [浏览器点击记录](../../../fly2twin_work/truck/runs/A-da3-15000/browser/report.json)

## 在同一批照片上换成原版 VGGT-1B

打开第 112 个开发机位的三联图。原图左上角的屋檐、树叶和右边大楼的边缘清晰，重建图在这些位置出现大块模糊和漂浮纹理。车斗、后灯和路面轮廓保留得更好。该帧只有 12.94 dB，是 A 的 31 张开发图中最低的一张。第 168 帧为中位，第 192 帧最高。[第 112 帧](../../../fly2twin_work/truck/runs/A-vggt-15000/evaluation/ply/112-pair.jpg) · [三个固定视角](../../../fly2twin_work/truck/teaching/A-vggt/fixed-views.jpg)

1. 按深度文档取得模型的固定版本。4 图和 16 图探针输出 518×294 的光轴深度，两次融合分别保留 21,932 和 56,868 点。打开 18 窗尺度图，第一窗的解为 4.241 个工作单位／预测单位。逐窗乘上各自比例再把像素反投影。[前向与融合命令](depth.md) · [窗口尺度与轨迹残差](../../../fly2twin_work/truck/teaching/A-vggt/window-scales.png) · [深度与过滤图](../../../fly2twin_work/truck/A/fuse/vggt-1b/depth-fusion.png)
2. 从 232,304 个体素点按 seed 42 采样 40,000 个作初始化。2k、4k、15k 步分别达到平均 17.29、17.76、18.43 dB。最差帧的背景在最后仍有误差。点开并排图，先看纹理何时出现，再对照损失曲线与高斯数。[同一帧的三个检查点](../../../fly2twin_work/truck/teaching/A-vggt/training-progress.jpg) · [训练曲线](../../../fly2twin_work/truck/teaching/A-vggt/training-curve.png)
3. 播放 30 秒漫游。6.08 秒看车头后的背景，23.33 秒附近的相邻帧颜色变化最大。24 秒切到侧移轨迹，25.42 秒车斗上方树叶出现模糊，低于 0.1 的透明度像素占当帧 0.34%。诊断图从左到右是 RGB、透明度和光轴深度。[漫游视频](../../../fly2twin_work/truck/runs/A-vggt-15000/video/walkthrough.mp4) · [诊断图](../../../fly2twin_work/truck/runs/A-vggt-15000/video/diagnostic.jpg) · [逐帧数据](../../../fly2twin_work/truck/runs/A-vggt-15000/video/per-frame.csv)
4. 打开完整 PLY 并检查 31 个固定视角。高斯数为 742,216。保存与重载之间，最差视角的平均 8 位通道差为 0.000312。转到碰撞表面，打开线框、点击车体，再点击缺测区。射线击中三角面时返回交点。中央矩形 74,555 条射线中有 68,233 条命中，上方四分之一命中 19.20%。[重载结果](../../../fly2twin_work/truck/runs/A-vggt-15000/evaluation/ply/reload.json) · [点选碰撞面](http://127.0.0.1:8767/surface.html?run=A-vggt-15000) · [与激光扫描对照](geometry.md)

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
python -m scripts.truck.run_arm A vggt-1b A-vggt-15000 --lpips --video --surface
python -m scripts.truck.teaching_figures "$TRUCK_WORK/runs/A-vggt-15000" "$TRUCK_WORK/teaching/A-vggt"
```
