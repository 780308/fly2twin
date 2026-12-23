# Fly2Twin Phase XIII 场景包随附说明

本说明适用于文件清单中列出的单个重建资产。保存和转交时请将本说明、适用的许可全文及校验清单与模型一同保留。全部资产用于研究评估。数据来源、第三方软件与模型各依自身授权。包内不含外部渲染器、策略、Isaac Sim、原数据压缩包或独立参考 OBJ。

## 图像、深度与场景衍生物

- 文件名以 `fr1`、`fr3` 开头的包来自 TUM RGB-D SLAM Dataset and Benchmark 的 Freiburg1 Room、Freiburg3 Long Office Household。作者为 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers。[发布页](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 文件名以 `icl` 开头的包来自 Ankur Handa、Thomas Whelan、John McDonald、Andrew J. Davison 的 ICL-NUIM Living Room kt0。客厅原始模型作者 Jaime Vives Piqueres。[数据集](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html) · [原模型说明](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。
- Fly2Twin 的处理包括图像与轨迹关联、坐标轴和单位变换、特定机位选择、融合和重建。`A` 包含照片投影图集，`B` 改用训练后重新渲染的图集，两者都包括派生的米制场景、观测地图、碰撞几何及试拍画面。`H2` 是由训练观测生成的 SH3 高斯与相机参数。颜色和几何可能缺失或失真。变换、裁剪和再渲染由本项目完成。原作者没有为本项目的结果背书。

## A 与 B 包里的 TurtleBot3 Burger

ROBOTIS-GIT/turtlebot3，版本 `90a68bd2e3c61c12966779da89d8eeaec82730e9`，`turtlebot3_description` 2.3.7，作者 Darby Lim、Pyo、Will Son。[包声明](https://github.com/ROBOTIS-GIT/turtlebot3/blob/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description/package.xml) · [源 URDF](https://github.com/ROBOTIS-GIT/turtlebot3/blob/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description/urdf/turtlebot3_burger.urdf) · [源网格](https://github.com/ROBOTIS-GIT/turtlebot3/tree/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description/meshes) · [上游 Apache License 2.0](https://github.com/ROBOTIS-GIT/turtlebot3/blob/90a68bd2e3c61c12966779da89d8eeaec82730e9/LICENSE)。完整英文许可随 A/B 外包提供，文件为 `LICENSE-TurtleBot3`。

**修改说明。** Fly2Twin 将 `burger_base.stl`、`left_tire.stl`、`right_tire.stl` 和 `lds.stl` 转为米制 USD 显示网格 `robot_visual.usdc`。`robot_geometry.json` 记录来源、变换、网格统计和原始文件 SHA-256。`model.json`、`burger_dynamics.usda` 和组合场景使用从 URDF 派生的车身与轮子参数，合并了固定外壳惯量，对齐了轮轴，以被动球近似后脚轮，加入 PhysX 关节、驱动和接触报告。该模型用于仿真，不能直接给出任意真实机器人的安全距离。H2 包不含机器人模型。

[项目、结果与复跑说明](https://github.com/780308/fly2twin/tree/research/phase13-real2sim-assets-2026-12-23/study/phase13)
