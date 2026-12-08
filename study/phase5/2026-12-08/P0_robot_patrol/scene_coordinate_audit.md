# S20 九楼场景坐标审计

选用 `cal_dev_high_excitation` 窗口的 Livox MID-360 和同源 FAST-LIO。距离、平移和网格均以米计。保留 897 个测量位姿与 2,841,690 条配准射线的输入证据。 [输入路径与哈希](map_and_collision/source_manifest.json) · [完整坐标矩阵](coordinates.json)

| 坐标变换 | 依据与约定 |
| --- | --- |
| IMU ← LiDAR | 历史固定 B，旋转为单位阵，平移 (−0.011, −0.02329, 0.04412) m |
| FAST-LIO `camera_init` ← IMU | 源消息 `camera_init ← body`，在设备时基上按每个 LiDAR 点的时间关联位姿 |
| 重力对齐坐标 ← FAST-LIO `camera_init` | 末 200 条 IMU 重力状态取中位向量并对齐 −Z；坐标始终为右手 |
| Map ← 重力对齐坐标 | 沿 Z 平移 1.531385 m，保留地面坡度 |
| World ← Map | 单位矩阵，USD 每单位 1 m |
| Map ← Proxy Base Link | 跟踪位置在地面拟合面上，`Rz(yaw)`，+X 向前、+Y 向左、+Z 向上 |
| Map ← RGB | 未知。相机照片单独显示，标定留出门未通过 |

重力中位向量在 FAST-LIO 中为 [6.42152, 0.16365, −7.41309] m/s²。变换后的水平分量小于 10⁻⁹ m/s²，竖直分量为 −9.80901 m/s²。末 200 样本的方向散布 P95 为 0.1095°。Map 中的地面模型为 `z = −0.00789668 x + 0.00283305 y`，法线与 IMU 向上相差 0.4807°。22,914 个历史留出候选回波的拟合残差 P50/P95 为 8.62/81.54 mm。重力回执来自 IMU 状态和实测地面，USD 的 up-axis 仅登记变换结果。 [重力原始样本](gravity_source_last200.csv) · [Phase III 标定边界](../../../phase3/2026-12-05/S20_calibration/recapture_protocol.md)

打开 [地图与碰撞面](map_and_collision/README.md) 查看哪些位置具有自由、占据或未知证据。当前验收按米制 LiDAR 坐标限定，RGB 保持独立。
