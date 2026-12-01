# 第六天 · Truck 表面、碰撞与自由空间

用固定 D 深度重建了三份原始 TSDF 网格和五份处理网格。8/8 份资产通过独立进程重载、激光对照和分区射线。把同一底网格从 119,999 面简化到 60,000 面，31 个开发视角的全图命中从 209,128 变为 209,115，分母均为 298,220。选用 60,000 面版本做 Isaac Sim 5 静态碰撞导入，CPU PhysX 的 20 条命中或未命中与独立 Open3D 查询全部吻合。 [候选对照图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/evaluation/candidate_comparison.png) · [CPU PhysX 回执](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_04/isaac_probe.json)

## 资产层与验收

| 表示 | 当前可回答的问题 | 还需什么证据 |
| --- | --- | --- |
| Gaussian PLY/SPZ | 从新视角渲染外观，可重开指定相机对照。 | 显式表面与物理碰撞需独立几何。 |
| 融合点云 | 在哪个坐标系观测到了稠密点，可查稀疏区与离群。 | 连续表面、遮挡后未知区和可通行空间需要独立表示。 |
| TSDF / 彩色 Mesh | 在给定深度与融合参数下提取怎样的连续表面。 | 需查薄结构、断面、拓扑、覆盖和度量。 |
| 碰撞 OBJ / USD | 指定三角面在给定尺度和引擎中的静态射线命中。 | 物体动态、接触稳定和导航清障要各做任务验收。 |
| 语义 / 对象 | 选择、编辑和绑定对象时使用的类别及实例。 | 这次没有对象分割、实例 ID 或物理材质。 |
| 占据 / 自由空间 | 在可追溯观测条件下登记 occupied/free/unknown，用于规划。 | 需要度量坐标、已确认重力/地面、遮挡未知标记、碰撞体和任务清障。 |

## 固定输入与网格对照

输入为历史 D 的 220 张训练图、相应位姿及原版 VGGT-1B 的固定深度与掩码，工作深度网格 294×518。虽然缓存文件名为 `depth_m.npy`，本数据在融入 TSDF 时使用 D 的任意工作单位。重新用核心多视图逻辑得到 16,055,405 个支持像素，所有体素和截断组合共享同一输入。每份网格按 Open3D 的 depth sampling stride 2 融合，固定工作深度带 0.3–4.0，无补洞。31 张开发图只提供固定查询机位。独立进程从保存文件重载原始 PLY 与处理后 OBJ。构建约 19 秒、评价约 52 秒，峰值 RSS 分别约 1.03 和 2.99 GiB。 [输入/参数/产物哈希](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/assets/run.json) · [逐帧支持](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/assets/support.csv) · [Open3D TSDF](https://www.open3d.org/docs/0.19.0/python_api/open3d.pipelines.integration.ScalableTSDFVolume.html)

几何采用相同固定 D→激光 Sim(3)、官方裁剪体、每网格 200 万个按面积采样（seed 42）、2.5 mm 体素、严格小于 5 mm 的双向最近邻。固定激光分母为 6,251,918 点。每个候选独立记录重建点分母、双向命中、距离 P50/P90 和 F-score。全图射线分母都是 298,220，中央 74,555，上四分之一 76,570，下四分之一 72,540。分区是图像区域，按第一处正向交点计数。 [精确分母与计数](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/evaluation/comparison.csv) · [完整评价摘要](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/evaluation/summary.json)

| 候选 | 体素 / 截断（工作单位） | 连通分量 | 面数 | 边界 / 非流形边 | 退化面 | 激光 F-score | 开发全图 / 上四分之一命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线原始 | .025 / .10 | 336 | 191,702 | 18,070 / 0 | 0 | 21.320% | 209,208 / 14,858 |
| 更细原始 | .020 / .10 | 472 | 315,126 | 21,360 / 0 | 4 | 20.947% | 210,010 / 15,095 |
| 更宽截断原始 | .025 / .14 | 286 | 201,250 | 12,626 / 0 | 0 | 20.506% | 210,346 / 15,278 |
| 基线 120k，过滤 <12 面 | .025 / .10 | 66 | 119,999 | 13,973 / 0 | 0 | 21.321% | 209,128 / 14,822 |
| 基线 60k，过滤 <12 面 | .025 / .10 | 94 | 60,000 | 10,544 / 0 | 0 | 21.418% | 209,115 / 14,805 |
| 基线 120k，过滤 <60 面 | .025 / .10 | 22 | 119,999 | 13,429 / 0 | 0 | 21.455% | 209,015 / 14,764 |
| 更细 120k，过滤 <12 面 | .020 / .10 | 98 | 119,999 | 13,371 / 0 | 0 | 20.951% | 209,897 / 15,036 |
| 更宽截断 120k，过滤 <12 面 | .025 / .14 | 39 | 119,999 | 9,651 / 0 | 0 | 20.542% | 210,292 / 15,259 |

对照 120k/60k 时，原始 PLY 的 SHA-256 相同。新 120k OBJ 与历史 D 的 120k OBJ 逐字节一致，SHA-256 为 `2052b55ad0560208904cff6676ce03d3b78bc0ba91423cc9960be7f62a7d5028`。60k 版少 13 个全图命中、少 17 个上部命中，连通分量由 66 增至 94。加严小分量过滤则将分量降至 22，其静态查询仍有开边界。更宽截断的开发射线命中略增加，但激光 F-score 从 21.321% 降至 20.542%。这说明这里的覆盖提升和贴近扫描的精度可以朝不同方向变化。用 60k 版作为精简静态查询候选，保留原网格用于复核。 [60k 固定视角原图及命中图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/evaluation/base_60k/raycast.jpg) · [60k 逐帧分区射线](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/evaluation/base_60k/rays.csv)

## 尺度、坐标和几何复核

官方 `Truck_trans.txt` 把公开参考模型坐标转到激光坐标，尺度约 1.312523。D 的工作坐标使用单独冻结的变换 (P_{scan}=1.842895\,R\,P_{D}+t)，每个候选应用同一矩阵并通过输入指纹核验。相机中心同样用 (sR C+t)；相机朝向只乘 (R)。对同一网格和三处相机，先变换世界网格与相机再做投影，和相机局部坐标先乘尺度的最大差为 (7.11\times10^{-14})。逆变换顶点最大误差为 (1.78\times10^{-15}) 工作单位。官方裁剪使用激光 Z 轴，等价于 D 坐标中的方向 (0.104902, −0.938533, −0.328862)。USD 使用对齐后激光坐标并平移至局部原点，记录 `metersPerUnit=1` 与 `Z` up。这里的米来自公开评价协议的对齐，Z-up 与重力是静态试验设置。可信地面高度、可通行空间及实测重力仍缺证据。 [完整变换与边界](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_surface_01/evaluation/coordinates.json) · [USD 网格与原点元数据](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_04/mesh_payload.json)

## Isaac Sim 5 实测

6000 上用已有的 `isaac-sim-5.0.0-turbovnc:local` 镜像另起隔离容器。镜像内版本为 `5.0.0-rc.45+release.23960.184afb15.gl`，Kit 107.3.1。4090、5090 的 SSH 都在握手前超时，驱动和 Isaac 能力保持未知。 [本轮远端复核](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/day7_closure_01/ssh_recheck.json)

模拟 USD 有独立彩色可视网格与 60,000 面静态碰撞网格。重载 PLY 和 OBJ 的点顺序不同，最近邻映射确认逐顶点一一对应并保留三角形索引。USD 重开后可视/碰撞的顶点最大偏差约 15.4 μm。Isaac 运行以 CPU MBP、关闭 GPU dynamics，显式 attach stage 并步进 24×1/60 秒。4 个开发机位共 20 条筛选射线，分别有 12 条明确前表面命中及 8 条未命中。PhysX 20/20 匹配 Open3D，命中的引擎 collider 都为 `/World/Truck/Collider`，最大距离差约 0.95 μm。这个结果验证此静态碰撞体的装载、单位、原点和指定射线查询。 [USD 场景](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_04/truck_collision.usda) · [可审计射线回执](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_04/isaac_probe.json) · [Kit 日志](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_04/kit.log) · [PhysX 手动步进机制](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/simulation_control/simulation_control.html)

第一轮 USD 写入发现 NumPy 标量与 `Gf.Vec3f` 的绑定类型不兼容。转为 Python float 后，第二轮 USD 已重开，依赖 timeline 自动连接时仅 8 条未命中通过。第三轮显式 attach 同一 SHA-256 的 USD 后命中测试通过。随后检查彩色显示时定位到顶点色索引被覆盖，第四轮重导网格并在重载时核对 34,661/34,661 个顶点色，再次通过同一组 20 条射线。每次使用独立运行目录。 [第 1 轮错误](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_01/exception.txt) · [第 2 轮射线](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_02/isaac_probe.json)


**RTX 视口实图。** 在同一 SHA-256 的最终 USDA 上用本机 Isaac 5 的真实 RTX 视口输出 800×500 彩色 PNG，完整解码后 RGB 标准差为 32.74，肉眼可辨卡车、残余孔洞和周边背景片面。由于非 root 容器默认缓存路径不可写，改用两个隔离临时挂载。最终截图成功返回 LdrColor，按项目锁运行的 GPU 起始空闲 6,523 MiB，最低 1,591 MiB，保留超出启动空闲的 20%。校验截图后主动关闭本轮容器，进程退出 0，释放项目 GPU 锁。 [原生视口截图](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_screenshot_05/isaac_viewport.png) · [截图回执](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_screenshot_05/screenshot.json) · [GPU 采样](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/d6_isaac_screenshot_05/gpu.csv) · [引擎捕图 API](https://docs.omniverse.nvidia.com/kit/docs/omni.kit.viewport.utility/latest/omni.kit.viewport.utility/omni.kit.viewport.utility.capture_viewport_to_file.html)

`recon sim` 使用点云构造飞行体积并评价 DiffDrone-PyTorch3D。Truck 缺少独立验收的地面、重力与飞行自由空间，本轮使用静态表面与射线，未运行飞行规划。未命中和遮挡后区域保持未知。

[复跑与打开方式](README.md)
