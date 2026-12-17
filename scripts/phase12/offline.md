# Fly2Twin · Freiburg1 Room 离线场景

解压至任意新目录，保留内部文件名和相对位置。打开 `index.html`，点击缩略图切换影片，点图可放大。推荐片与高斯纹理片均保留起步和停车。并排片将两个原生画面等比缩小，按相同的物理求解时刻配对。

| 想核对的内容 | 从这里打开 |
|---|---|
| 推荐场景 | 在 Isaac Sim 5 打开 [scene/scene.usda](scene/scene.usda)。资源包括材质、机器人机构、外观和碰撞层，米制 Z 向上。播放 USD 时间线不会自动启动闭环巡检。 |
| 完整高斯 | [model/export/scene.json](model/export/scene.json) 指向高斯 PLY、相机和便携检查点。保留整个 `model` 目录。 |
| 实测表面 | [geometry/registered_rgbd_tsdf.ply](geometry/registered_rgbd_tsdf.ply) 为照片与高斯纹理共用的 TSDF，旁边的 `tsdf_points.ply` 为训练深度融合点云。 |
| 生成过渡帧的依据 | [evidence/witness/trace.json](evidence/witness/trace.json) 记录原始帧、模型、三角面、纹素、实际像素和求解时刻。同目录有无标记原图、源图、图集和原生帧。 |
| 模型、导航和影片 | [evidence/checks.json](evidence/checks.json) 汇总重开结果。`evidence/C0_RGB` 与 `evidence/C0_H2` 中的文件可独立核对每一帧、姿态、接触和轨迹。 |
| 静态对照 | `evidence/native` 含开发相机和隐车原图。查 `evidence/score_C*` 中的逐机位表。3 个训练机位单列，20 个开发机位整图等权。 |
| 完整性 | [manifest.json](manifest.json) 记录入口与摘要。在解压后的本目录用 `sha256sum -c SHA256SUMS` 检查全部文件。 |

## 交互查看

影片、阶段对照和证据图可直接在本地打开。要查看三维内容，在当前解压目录中运行 `python3 -m http.server 8090 --bind 127.0.0.1`。点页面下方的“进入 3D 查看器”，或打开 [本机查看器](http://127.0.0.1:8090/viewer/index.html?manifest=../model/export/scene.json&quality=high&allowSoftware=1&benchmark=1)。按 V 切换 50k 高斯与 60,000 个初始化点，按 H 隐藏界面。首次加载约 354 MB，需 WebGL 2。软件渲染可能需要几分钟。结束时在终端按 Ctrl+C。此处仅查看重建内容，物理结论请查实走记录。

模型页给出五项复现门各自的结果，`manifest.json` 的 `model_numeric` 为数值结论。正确记录的一项未达标会保留在包中。审计记录中的原服务器路径用于追查来源。重建及重新启动轮驱请使用研究分支中的 [服务器指南](https://github.com/780308/fly2twin/blob/research/phase9-tum-3dgs-long-patrol-s20-metric-2026-12-11/study/phase12/reproduce.md)。需要原始数据、已配置的 Python 和 Isaac 环境及 GPU。

本轮以 TUM RGB-D Freiburg1 Room 的实测深度和动捕位姿建图。仿真读真值定位，轮关节和接触决定车体运动。照片和高斯两路分别把训练照片、H2 渲染图烘焙到同一网格。完整 3DGS 直接在 Isaac 中显示、无动捕建图和实车导航都未在此验证。

数据源为 TUM RGB-D Benchmark，Freiburg1 Room，Sturm 等，2012。机器人外观来自 ROBOTIS TurtleBot3 Burger，原始版本和许可存于 `licenses`。
