# 本地观看与资产来源

直接打开 index.html 可看原生长程视频、技术对照、TUM 工程路线运动对照和固定视角重建比较。切换长程影片时保留当前播放时间。视频、图片和模型均在本地。

## 交互式高斯与点云

在展示目录执行以下命令，再从浏览器打开 http://127.0.0.1:8099/ 。点击“交互式高斯与点云”，在 T1 和 T2 之间切换，按 W 前进、V 切换点云。每组包含完整 SH3 PLY、同阶量化 SPZ、初始化点云、相机档案和场景描述。视角比较按 TUM 动捕相机固定，场景单位为米。

```bash
python3 -m http.server 8099 --bind 127.0.0.1
```

## 归属与改动

- King’s Hall, Skokloster Castle 原始扫描由 Skokloster Castle 提供。Habitat-Sim 项目注明原扫描 CC BY，分发数据包标注 CC BY-NC 4.0。本项目从其 GLB 转换 USD 视觉层，提取实测碰撞面并录制新巡航。[Habitat-Sim 许可及署名](https://github.com/facebookresearch/habitat-sim#license) · [Habitat test scenes 数据包](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes)
- TUM RGB-D Benchmark Freiburg1 Room 采用 CC BY 3.0。本项目沿用冻结相机和划分，重新训练两组高斯、测量导航区并组合 PhysX 场景。[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
- TurtleBot3 Burger 官方模型来自 ROBOTIS turtlebot3_description，Apache-2.0。Fly2Twin 沿用第六阶段差速轮动力学和第八阶段 CAD 展示材质。[ROBOTIS 对应提交](https://github.com/ROBOTIS-GIT/turtlebot3/tree/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description)
- S20 数据来自项目自采，本轮使用指定开发窗口。度量、时间和导航结论详见项目 study/phase9/2026-12-11/final_report.md。实验数据目录为 fly2twin_work/phase9_20261211/。
