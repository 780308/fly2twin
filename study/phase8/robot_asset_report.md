# Burger 视觉资产与刚体装配

Phase VI 的 URDF、车型配置和机器人 USD 已冻结。此次从同一 ROBOTIS 提交取得 URDF 指定的四个二进制 STL，按毫米转米，将顶点写入独立的 `robot_visual.usdc`。模型包含多层带孔底板、电机与固定件、轮胎与轮毂、前后结构和 LDS 雷达。显示材质依 CAD 壳体分组，使用石墨色底板、琥珀色顶板、橡胶、金属与电路板饰面。轮毂局部着色便于观察实际转动，颜色为展示配色。[固定版本上游](https://github.com/ROBOTIS-GIT/turtlebot3/tree/90a68bd2e3c61c12966779da89d8eeaec82730e9/turtlebot3_description/meshes) · [Apache-2.0 许可](../phase6/2026-12-08/P0_robot_model/robot_description/LICENSE-TurtleBot3) · [获取与校验](../../scripts/phase8/robot/assets.py)

| 显示件 | 数据来源及定位 | 运动来源 |
|---|---|---|
| 车身 | 官方 `burger_base.stl`，96,524 面；URDF 局部 X 平移 −32 mm | `Base/Appearance/Chassis` 随底盘刚体 |
| 雷达 | 官方 `lds.stl`，14,566 面；相对底盘 (−32, 0, 172) mm | `Base/Appearance/Lidar` 随底盘刚体 |
| 左右轮 | 官方左右 STL 各 21,672 面，半径 33 mm，CAD 半宽约 9.1 mm | 分别挂在 `LeftWheel` 和 `RightWheel` 刚体局部原点，沿原关节 +Y 轴转动 |
| 后支撑 | 上游后支撑连杆无独立 visual；保留车身 CAD 的后支架，在离底盘 (−81, 0, −4) mm 的实际被动支撑刚体上显示同半径 6 mm 的滚珠 | `Support0/Appearance/Ball` 随真实求解的球形支撑 |

原 USD 的车身盒、雷达圆柱、轮胎圆柱和支撑球继续承担碰撞；展示层单独隐藏这五个粗形体。四个刚体、两主动轮力驱动、后支撑球关节、总质量约 1.002 kg、0.160 m 轮距和控制配置沿用 Phase VI 文件。四个上游源网格 SHA 和转换后的各部件包围盒随工程存放于 `robot_geometry.json`。CAD 轮胎比 18 mm 物理胎宽约 0.2 mm，底盘局部可见几何占据 X [−0.10077, 0.03677] m、Y [−0.08910, 0.08910] m、Z [−0.01012, 0.18100] m。直立时可见模型最大水平半径 0.10454 m，物理模型保守半径 0.12371 m，规划环半径 0.134 m。实际俯仰、滚转、接触与转轮读回另由正式路线验证。[装配代码](../../scripts/phase8/robot/build.py) · [原物理参数](../phase6/2026-12-08/P0_robot_model/license_and_source.md)

在正式运行的 1,670 个拍摄时刻分别比较四个刚体与其 USD 世界姿态。最大平移差约 10.3 nm，最大转角差 0.000488 rad；各显示件相对于 USD 父刚体的继承矩阵误差为零，两驱动轮从刚体相对旋转计算出的转角与关节读数最大差 5.04 × 10⁻⁷ rad。源码重新装配后的逐文件 SHA-256 与正式包一致。[正式动力学与挂接回执](physics_validation.json)

底盘仰视图中，两驱动轮分居两侧。后支撑特写显示浅色滚珠位于底板后端的黑色支架内。该原生装配视图临时隐藏房间，并从底盘下方布光；滚珠和支架保持原装配位置。[滚珠特写](previews/rear_support.webp)
