# 机器人模型选择

采用 ROBOTIS TurtleBot3 Burger 参数派生的动态差速底盘。原始采集 S20 的宇树机型仍未知。官方 Burger 上游文件包含底盘、轮几何和惯性；本轮导出四个动态刚体、两个 Revolute Joint 和一个被动球形支撑关节。实测包络半径 0.123709 m，规划向上取到 0.134 m，最高点 0.19125 m。[参数与许可证](license_and_source.md) · [上游冻结 URDF](robot_description/turtlebot3_burger.urdf) · [动力学验收](dynamics_baseline.md)

决策代理在 90 分钟上限内检查了以下候选。

| 候选 | 本机和源文件的核验 | 选择依据 |
|---|---|---|
| Unitree Go2 + VR-Robo | 官方 5.0 IsaacLab 路径的 USD 顶层全读 8,142 字节，SHA ba171c972b987d8c8fb7157ccad2ba9c0c1fed105755d2d8af46bef96cc11c6d；需外部相对引用。VR-Robo 低层权重 SHA 0ff6ef329558fe559cc03818db2a60913648bf5fe4f209560f90f85151153bf1。动作代码用 RSL-RL ActorCriticRecurrent 加载 state dict，调用 CUDA 和 Isaac Lab 观测接口。 | 当前选定的 Isaac 5 CPU 镜像缺匹配的旧 Isaac Lab、RSL-RL 后端。官网站姿 70×31 cm 对应完整水平转动半径约 0.383 m，加同一净距后，历史 TUM 6,400 个候选中心中可行数为 0。 |
| Warp 四足、ANYmal/Spot | 镜像内 Warp 四足示例固定 12 关节角，URDF SHA dcb8d0261a6b3d1d91f86d4b25c9efb847ad62702074ea9339f89562da332304，关节缺上下限。其他策略包装依赖外部资产或单独权重。 | 本轮环境缺少可独立重开且能跨这两个真实场景执行的站立/步行证据。 |
| Carter、Jetbot、Kaya | Carter URDF 已定位，SHA 4fad90d15688c8fcb4e1fac3f00c786751cdd58998ad9059f27589cf214dc5c9。Jetbot 例程引用外部 USD，Kaya 是三全向轮。 | 在已经测到的局部空间建立同一套轻量差速基线，选择有公开参数的较小机体。 |

决策层用真实历史 TUM 图先筛旋转包络。额外净距 0.12071 m 下，半径 0.31 m 有 0 格、0.30 m 有 1 格，0.25 m 有 5 格且最大分量 3；0.135 m 有 40 格且最大分量 18。该预筛使用旧体层，本轮已用真实射线重算 0.025–0.20 m 高度支持，再做连续扫掠与真实接触。官方远端 USD 在此次检查可访问；决定切换的原因是控制器依赖、机身尺寸与两场景共同的可测试范围。[Go2 产品规格](https://www.unitree.com/go2) · [官方 Isaac 资产](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd) · [ROBOTIS Burger 源](https://github.com/ROBOTIS-GIT/turtlebot3/blob/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description/urdf/turtlebot3_burger.urdf)
