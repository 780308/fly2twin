# Truck 精细化复现

[图文手册 · 单文件 HTML](../../../fly2twin_work/truck/teaching/Truck-重建教程与对比.html) · [历史方法与 Truck 指标比较](historical_comparison.md) · [重建教程 Markdown](tutorial.md)

**主成果 E 采用增量式 COLMAP 相机、公开原版 VGGT-1B 前馈深度、Fly2Twin 多视图融合与 gsplat。** 从 251 张照片注册相机，用 220 张训练图重建，另用 31 张冻结的开发图评价。最终重建含 1,117,101 个 SH3 高斯。按训练前登记的选型规则，直接交付 D 的 15,000 步终点作为 E。

[播放 30 秒重建视频](../../../fly2twin_work/truck/runs/D-vggt-15000/video/walkthrough.mp4) · [打开交互展厅](http://127.0.0.1:8767/) · [点选静态碰撞表面](http://127.0.0.1:8767/surface.html?run=D-vggt-15000) · [下载可离线打开的场景 ZIP](../../../fly2twin_work/truck/packages/truck-vggt.zip)

服务器桌面可直接打开展厅。在 VS Code Remote SSH 的「端口」页转发服务器端口 **8767**，本机浏览器再打开上方链接。离线查看时把 ZIP 复制到自己的电脑，解压并在解压目录执行 `python3 serve.py --port 8767`。观看视频可拖动进度条。进入三维场景后拖动转向、按 WASD 移动、V 切换点云。硬件 WebGL 和软件 WebGL 各有入口。

## 什么改变了结果

| Truck 输入与相机 | 同一组的深度 | 分辨率 | 平均 PSNR / dB | 平均 SSIM | 平均 LPIPS ↓ |
|---|---|---|---:|---:|---:|
| A 处理包公开相机 | VGGT-1B | 640×357 | 18.43 | 0.7294 | 0.2211 |
| B 重估全局相机 | VGGT-1B | 640×357 | 15.87 | 0.6137 | 0.3796 |
| **D 换增量式求解 → E** | **VGGT-1B** | **640×357** | **19.77** | **0.7604** | **0.1799** |
| A 处理包公开相机 | DA3 | 640×357 | 17.21 | 0.7016 | 0.2741 |
| B 重估全局相机 | DA3 | 640×357 | 15.41 | 0.6019 | 0.4234 |
| D 换增量式求解 | DA3 | 640×357 | 16.62 | 0.6815 | 0.3140 |
| C-stills 官网采样图 | VGGT-1B | 640×354 | 18.27 | 0.7205 | 0.2257 |
| C-stills 官网采样图 | DA3 | 640×354 | 16.75 | 0.6775 | 0.3046 |

- **前端。** B 虽然注册了 251/251 张图，轨迹有三处 149°–169° 的方向跳变。D 复用 B 的匹配数据库、更换求解器，三处翻转消失。B、D 使用逐字节相同的 VGGT 预测窗口，分别根据各自相机求深度比例、融合和训练。多视图支持率由 75.82% 升到 99.35%，28/31 个固定视角的 PSNR 提高，平均增加 3.90 dB。[轨迹、观测与相机复核](frontend.md)
- **深度。** 固定 A 的照片、相机、初始化采样规则和训练排程，换用 VGGT-1B 后平均 PSNR 增加 1.22 dB。DA3 与 VGGT 各自输出点云、深度先验和实际初始化点集。开发图未参与前馈深度或外观训练，SfM 使用了开发机位的 RGB。[真实窗口、尺度与融合](depth.md)
- **训练。** D 在同一条排程训练到 2k、4k、15k 时，平均 PSNR 为 18.17、19.03、19.77 dB。15k 时每张训练图被访问 68 或 69 次。D 比 A 的最终 PSNR 中位数高 1.97 dB，平均 SSIM 高 0.0310，25/31 个视角的 PSNR 提升。[同一机位的三个检查点](../../../fly2twin_work/truck/teaching/D-vggt/training-progress.jpg) · [检查点表](../../../fly2twin_work/truck/comparison/checkpoints.csv)
- **可见缺陷。** 第 248 帧，D 的近景灰色漂浮物挡住大半车身，只有 11.36 dB。A 在该帧为 14.27 dB。第 168 帧和第 32 帧可看清车斗木板、车门和车轮。三维外观在靠近已观测表面时仍可能被浮点遮住。[D 的 248 帧](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/248-pair.jpg) · [A 的同一帧](../../../fly2twin_work/truck/runs/A-vggt-15000/evaluation/ply/248-pair.jpg) · [D 的代表性视角](../../../fly2twin_work/truck/teaching/D-vggt/fixed-views.jpg)
- **几何。** 官方激光有 807 万点。允许场景整体作相似变换后，D 融合点云的 5 mm F-score 为 2.84%，A 为 2.88%。D 的静态碰撞网格按同一配准评分为 21.32%，31 个开发机位的 298,220 条射线中有 209,128 条命中（70.13%），图像中央命中 91.50%。把几何用于静态查询时请加载碰撞 OBJ；高斯渲染用于检查外观。显示竖直由训练相机估计，场景登记为任意重建单位。[精度、覆盖和坐标变换](geometry.md)

C-stills 以官网提供的 251 张 1920×1080 采样图独立估计带径向畸变的相机并去畸变。其 31 个评价视角使用独立像素网格，表中单列。所有 Truck 结果采用每组全部 31 张开发图，逐图计算后等权平均。附表仅对相同帧号、源图 SHA-256 和分辨率做逐帧差值。[全组指标与成本](../../../fly2twin_work/truck/comparison/aggregate.csv) · [逐帧打分](../../../fly2twin_work/truck/comparison/fixed-views.csv) · [共域配对](../../../fly2twin_work/truck/comparison/paired.csv)

## 迁回自采 S20

F 固定 80 张训练图、8 张开发图和 2,000 步，在 512×512 的共同掩码内取得 16.56 dB、SSIM 0.6350。历史 PGSR 补覆盖组为 15.73 dB、0.6307，8 张图中有 6 张的 PSNR 提高。相同 8×8 像素分格下，初始点云的投影覆盖率从 69.37% 降至 22.83%。深度、初始化和训练归一化都有变化，下一次面向仿真的改进应优先核查缺测区域与训练深度支持。[逐帧比较](../../../fly2twin_work/truck/F/comparison/per-frame.csv) · [原图、历史和本轮渲染](../../../fly2twin_work/truck/F/comparison/qualitative-comparison.png) · [迁移条件](s20.md)

## 看片与检查资产

主片共 720 帧，24 fps，960×536。前 24 秒沿训练机位插值，后 6 秒沿横向偏移轨迹探索。跳到 21.67 秒看清晰的车头，再看 23.67 秒前轮附近的灰雾。23.96 秒车身重新清楚。第 248 帧的固定相机与视频中两个训练机位之间的插值相机有位置差异。开发相机三联图和视频都保留。[片尾时间对照](../../../fly2twin_work/truck/D_review_vggt/tail/tail.jpg) · [RGB、透明度与深度](../../../fly2twin_work/truck/runs/D-vggt-15000/video/diagnostic.jpg)

完整高斯 PLY 在独立进程重画了 31 张图。最差视角的平均 8 位通道差为 0.000764。Chromium 实际载入全部 1,117,101 个高斯，W 键前移 0.079 个工作单位。离线包共 124 个文件、391,543,350 字节，已在全新目录启动包内的 HTTP 服务并检查视频区间读取、完整 PLY 与 OBJ 指纹。展厅 114 个不同链接均已返回有效内容。[高斯切换、视频定位与点击命中](../../../fly2twin_work/truck/runs/D-vggt-15000/browser/report.json) · [离线重开记录](../../../fly2twin_work/truck/packages/truck-vggt-reopen.json) · [链接检查](../../../fly2twin_work/truck/showcase-links.json)

## 从资产、命令或教学开始

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
python -m scripts.truck.run_arm D vggt-1b D-vggt-15000 --lpips --video --surface
```

这个命令验证相机、划分、初始化与排程的身份后，复用已完成的产物。另起实验使用新运行名。要重启交互展厅，在同一环境中运行 `python -m scripts.reproduction.round2_serve --root "$TRUCK_WORK/showcase" --port 8767`。离线包内有完整 SH3 PLY、分档网页高斯、融合点云、相机、工作坐标说明、用于静态碰撞的 OBJ、激光配准、视频及本地查看器。[完整高斯](../../../fly2twin_work/truck/runs/D-vggt-15000/export/gaussians.ply) · [场景说明](../../../fly2twin_work/truck/runs/D-vggt-15000/export/scene.json) · [碰撞 OBJ](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/collision.obj) · [重开评分](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/reload.json)

[循序教学与现场操作](tutorial.md) · [独立验收与选型](closure.md) · [实测后冻结的计划](experiment_plan.md) · [环境和依赖](environment.md) · [数据与校验](data.md) · [前端对照](frontend.md) · [深度和尺度](depth.md) · [激光和碰撞](geometry.md) · [迁回自采 S20](s20.md) · [逐阶段成本](../../../fly2twin_work/truck/comparison/costs.csv) · [磁盘占用](../../../fly2twin_work/truck/comparison/storage.json)

## 成本

八次 Truck 正式训练各 15,000 步，另一次 S20 训练 2,000 步。九次合计 122,000 次更新，训练壁钟合计 23 分 41 秒。D 的增量式前端在既有匹配上用时 42.91 秒，多窗融合 9.48 秒，训练 169.10 秒（峰值 CUDA 保留 2.62 GiB），渲染并编码主片 10.83 秒。A 的 18 窗 VGGT 前向合计 4.93 秒，D 复用这批原始预测。下载和排队耗时受当时网络与共享 GPU 影响。上述训练时间只含优化。运行、数据、权重和任务环境的占用分项见磁盘表。[阶段耗时与显存](../../../fly2twin_work/truck/comparison/costs.csv) · [按目录盘点](../../../fly2twin_work/truck/comparison/storage.json)

## 两项外部阻塞如何恢复

| 路线 | 实际阻塞 | 恢复点 |
|---|---|---|
| 冻结分支的 VGGT-Omega | 官方指定权重返回 HTTP 401 / GatedRepo。模块与真实四图预处理已通过。 | 获批账号在服务器上完成 Hugging Face 登录后，按深度文档校验指定 checkpoint，从四图前向继续。[权重与命令](depth.md) |
| C 从原始视频抽帧 | 官方 Google Drive 返回下载配额页。已保存 81,894,226 字节的可核验片段，原片应有 2,957,849,084 字节。 | 配额恢复后续传，或将完整原片置于数据目录的 `downloads/Truck.mp4`。先校验官方 MD5 并全段解码，再按真实 PTS 抽帧重跑 C。[原片检查和续跑](data.md) |
