# 04 · Habitat-GS 的画面、碰撞与通行

假设桌子底下能看见清晰的地板。相机画面已经回答了“那里长什么样”。机器人能否从下面经过还取决于桌面高度、桌腿间距和车身的大小。Habitat-GS 把高斯渲染和通行网格分开维护。高斯经相机投影得到 RGB 与深度。NavMesh 用三角面描述给定体型的 agent 在哪一片空间可以站立和走动。物理引擎的碰撞体处理车轮接触、刚体阻挡和动力学。论文第 3 节及图 3 把这些接口放在一张图上。 [论文](https://arxiv.org/html/2604.12626v1) [官方项目页](https://zju3dv.github.io/habitat-gs/)

本章实验编号为 `habitat/run_001`。版本固定为 `3cbb7d3bba0a8b1b52fa377275b516f36bd38e10`。L1 走读、L2 官方样例和 L3 TUM 开发导航对照已执行。 [进度](../habitat/STATUS.md)

## 从论文图 3 到程序

```mermaid
flowchart LR
    Camera["相机位姿与视场"] --> Sensor["CameraSensor"]
    GS["高斯 PLY"] --> Import["ResourceManager 导入高斯"]
    Import --> Sensor
    Sensor --> RGBD["RGB 和可用光轴深度"]
    USD["碰撞三角面与已观测支撑面"] --> Axes["Z-up 转 Y-up"]
    Axes --> Recast["PathFinder.build 调用 Recast"]
    Recast --> Nav["NavMesh 保存并重开"]
    Pairs["冻结的米制起终点"] --> Query["PathFinder 查询吸附、连通与直走"]
    Nav --> Query
    Query --> Check["与 A 路径共用静态扫掠检查器"]
    USD --> Wheel["PhysX 轮驱"]
```

- 视觉线路。官方 `gaussian_viewer.py:init_simulator` 给同一 agent 创建颜色和深度两种 `CameraSensorSpec`，分辨率用 `[H,W]`、视场角用度、相机位置用米。静态阶段资产由 `.gs.ply` 或 `.3dgs.ply` 后缀触发高斯导入。相机绘制先分普通和高斯 drawables，再由 `GaussianSplattingDrawable` 走 CUDA 与 OpenGL 互操作。高斯内核以可见权重累计深度并除以权重和，因此这里的深度是视线上的加权光轴深度。多层表面重叠时它可以落在两层之间。 [官方 Viewer](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/examples/gaussian_viewer.py#L225-L269) [后缀注册](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/src/esp/assets/Asset.cpp#L18) [传感器绘制](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/src/esp/sensor/CameraSensor.cpp#L128) [CUDA 深度](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/src/esp/gfx/gaussian_cuda_rasterizer/forward.cu#L378-L419)
- 通行线路。官方 `generate_navmesh.py` 读取三角网格并设置 agent 半径、高度、坡度和台阶。核心 `PathFinder::build` 把 `N×3` 顶点和 `M×3` 三角索引离散成高度场，过滤空间，按半径收缩可走区域，再输出 Detour 多边形。两个点进入查询时，`isNavigable` 会检查投影前后的距离，`findPath` 会先找附近多边形，再从路径走廊取折线。`tryStepNoSliding` 输出一次直行请求被裁剪后的三维终点。 [官网网格生成](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/tools_gs/generate_navmesh.py) [PathFinder 构建](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/src/esp/nav/PathFinder.cpp#L768) [PointNav 样本生成](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/scripts_gs/generate_pointnav_episodes.py#L105)

## L2 · 用发布的 `scene64` 逐点核验

样例的发布版本是 `9ea47e0f108f4d57db1087ab1468f320e729e72f`。同一个目录下有高斯 `scene64.gs.ply`、三角网格 `scene64.mesh.ply`、导航 `scene64.navmesh`。本次导航复查直接打开发布的 NavMesh，输入发布的 PointNav episode 0 和 1。路径分别长 **1.040883 m** 与 **2.874709 m**，均与发布的长度一致。将 episode 0 的目标在 Habitat 的 Y 轴上提高 10 m 后，目标不能站立，路径查询没有返回折线。 [样例文件](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/9ea47e0f108f4d57db1087ab1468f320e729e72f/val/scene64) [发布路径](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/9ea47e0f108f4d57db1087ab1468f320e729e72f/episodes/pointnav/val/content) [逐例证据](../habitat/scene64_verification.json)

从 Phase 13 仓库根目录运行以下命令。它会为每次复查创建新目录。

```bash
RUN=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/habitat/run_001
RECHECK="$(mktemp -d "$RUN/manual_XXXXXX")"
python3 scripts/phase13/habitat/static_sample.py \
  --nav "$RUN/cpu-build/Release/bin/phase13_habitat_nav" \
  --navmesh "$RUN/sample/scene64/scene64.navmesh" \
  --episodes "$RUN/sample/scene64/pointnav.json.gz" \
  --out "$RECHECK/static_nav"
```

预期在 `verification.json` 看到两个相同发布长度和一个不可达例子。打开 `queries.json` 比较原始与抬高后的目标，只有竖轴坐标变化。这个查询使用 CPU，场景高斯和碰撞网格文件均未加入该调用。

### 转动相机时，哪一层产生深度？

服务器中的对照图两列来自同一个发布样例的 RGB 与深度传感器。上排是 RGB，下排在统一的 0–3 m 显示范围内着色，原始深度保存在 float32 NPY 内。相机位于发布 episode 0 起点上方 0.65 m，使用 320×240、水平 90° 的针孔模型。

对照图在 `habitat/run_001/local_review/scene64_rgbd.png`。

程序日志记录 `GaussianSplattingDrawable` 导入并绘制 **667,466** 个高斯，以及 CUDA/OpenGL 的纹理注册。发布的 `.navmesh` 单独加载。`scene64.mesh.ply` 未进入此轮观测绘制。转 30° 后，RGB 有 **76,739/76,800** 个像素变化，深度有 **76,796/76,800** 个像素变化。复位后 RGB 完全还原，深度在 10 μm 加相对浮点容差内完全还原。三次观测均输出 **76,800/76,800** 个有限正深度。两个进程生成的三个 PNG 与三个 NPY 逐字节一致。 [传感器记录](../habitat/scene64_rgbd_report.json) [复跑](../habitat/REPRODUCE.md)


## L3 · 接入自建 Freiburg1 Room

对照 D 直接编译并调用固定提交的 Habitat-GS `PathFinder.cpp` 和其 Recast/Detour 子模块。项目适配器读取 A 场景组成中的 `measured_collision.usdc`，以原支撑和低障碍三角面构建，合计 49,458 面。米制基变换为 `(x,y,z) → (x,z,−y)`，是绕 X 轴 −90° 的旋转。以 TUM 坐标 `(-0.325, -0.325, 0)` 为例，输入 Habitat 时是 `(-0.325, 0, 0.325)`，输出折线再转回 TUM 坐标。 [坐标和输入代码](../../../scripts/phase13/habitat/compare.py) [原生查询适配](../../../scripts/phase13/habitat/nav.cpp)

实验使用 `r=0.134 m`、`h=0.19125 m`、最大坡度 15°、台阶上限 0.02 m。网格水平 0.02 m、竖向 0.01 m。Recast 把半径向上取整为 7 个水平单元，把高度向上取整为 20 个竖向单元，台阶向下取整为 2 个竖向单元。A 地图的附加净距与观测门留给共同检查器复核。NavMesh 在原始三角支撑上收缩一次。输出的 4 个岛总面积约 3.792 m²。代码未人工描画区域。 [官方取整实现](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/src/esp/nav/PathFinder.cpp#L779-L799)

44 条开发中，`findPath` 均能在内部投影后返回路径。只有 9 条的原始两个端点都通过 `isNavigable`，其中同样 9 条按 `tryStepNoSliding` 走到了目标。回看 `s1-01`，原始短段长 0.400 m，投影后返回 0.295 m，目标吸附约 0.105 m。若直接统计返回折线，0.105 m 的起终点改变会被算进通过率。在 `tum_dev/paths.json` 同时检查 `reachable`、`official_find_path`、`snapped_goal` 和 `snap_goal_distance_m`。共同静态检查器逐一重开 A 的 USD 碰撞面。3 条 A 与 D 均返回路径的例子，双方均约 0.400 m。D 候选的共同扫掠，基本足迹为 7 PASS、2 UNKNOWN，附加净距后为 4 PASS、3 BLOCKED、2 UNKNOWN。A 原地图有 3/44 条返回路径，三条均 PASS。看 `s1-05`，A 端点由于网格证据被阻挡，D 返回约 0.400 m 直线，原始车身扫掠通过，额外净距检查仍被阻挡。本轮保留 D 作为通行表示和吸附差异的诊断，A 的已观测通行规则继续用于放行。静态扫掠与 PhysX 轮驱各自采用另行记录的证据。 [D 逐例表](../habitat/tum_dev_paths.json) [共用检查器](../physical/README.md)

**常见误区。** 用 NavMesh 吸附点重算室内路线时，记录吸附发生在哪一端、位移多大、从原始起点走向吸附点是否可行。保留原始请求和官方返回两组坐标。

**自测。** 机器人半径若为 0.134 m，水平格边长为 0.02 m，为什么 Recast 用 7 格侵蚀？直接向下取 6 格会少覆盖多少？
**答案。** `ceil(0.134/0.02)=7`，即 0.14 m。6 格仅 0.12 m，比要求少 0.014 m。离散高度场上还要考虑格子形状、等值线简化和输入碰撞面的观测覆盖。

## 用冻结的车载相机读自建高斯

Freiburg1 的新高斯模型来自本轮 `fr1/run_002`。A 路线的 t0412 与 t0440 使用 `fr1/run_001` 轮驱实际记录。本轮两个子运行的米制调查文件完全一致，机位和碰撞采用同一个坐标系。高斯导出使用 SH3，颜色随视线方向变化。坐标转换既要旋转高斯的三轴主方向，也要把球谐各带变换到 Y-up。否则高斯的位置对了，高光等视角相关的颜色仍会朝向错误。Habitat 相机局部轴按右、上、后排列，所以还需把来自 OpenCV 的右、下、前变为右、上、后。 [转换代码](../../../scripts/phase13/habitat/pack_tum.py)

亲自打开服务器的 `habitat/run_001/local_review/fr1_same_camera.png`，从左到右是冻结 A 机位的照片纹理网格、D 的高斯 RGB、D 的光轴深度。第一排与第二排对应两个实际轮驱时刻。能在两路认出中央桌沿和下方地板，A 有未覆盖的黑色区域，D 在桌沿与周围低纹理区有拉丝和发虚。D 估计深度在两个相机帧的有限正值分别覆盖 98.93% 和 98.96%，正值覆盖量取自模拟器输出。它没有检验每个正值都落在真实表面。复位给出相同 RGB 和容差内一致的深度，是相机输入会驱动观测的检查。 [精确位姿和逐帧报告](../habitat/fr1_rgbd_report.json)

## 从 fr1 转到 fr3

[第 6 章](06_case_study.md)用同一台相机追到一条低障碍路径。先在[建网诊断](../habitat/diagnostic.md)找局部障碍面 82615。程序在障碍之前写 26,466 张支撑面，因此它在建网数组中的索引是 26,466 + 82,615 = 109,081。由 `area=0` 到 `area=63` 的转换发生在栅格合并或低障碍过滤。再用[有向车体](../physical/oriented.md)判断为什么原查询的行进方向和假设的停车方向可能有不同结果。
