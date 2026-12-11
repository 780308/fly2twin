# 连续路线与 PhysX 执行

TUM 全场最大保守分量的路线长 0.973 m，低速实走 0.960 m。回退场景选用 Skokloster Castle 的公开米制 King’s Hall 扫描。规划 12.503 m，14 个路点、7 次超过 25° 的转向，跨过 8 个 2 × 2 m 区域。路径从南侧开阔通道向西，经地砖区域向北绕过中部家具附近，再在开阔区域停车。打开路线图看起点和终点，再打开实际轨迹按连续 tick 核对。[路线图](traversability/kings_hall_coverage_route.webp) · [原始路线和逐段净距](routes/kings_hall_route.json)

Habitat 数据集包标注 CC BY-NC 4.0，Habitat 源项目以 CC BY 署名该原扫描。公有包的 GLB 和 Detour 文件均从本机实际读取并作 SHA。GLB 节点无变换，原网格为右手米制 Z-up，实测跨度 18.33 × 24.62 × 7.22 m。Detour 的 Y-up 点通过 (x, −z, y) 转入扫描坐标。以已有导航面作为支持搜索域，每候选格在原扫描网格上投五条下射线，检查水平面、坡度与格内高度变化；车高带障碍由实测扫描三角形投影确定。得到 80,836 格 Free、36,474 格 Occupied、65,840 格 Unknown，最大车身中心分量 8,846 格。保守扫掠沿用 0.134 m 包络和 0.12071 m 冻结边界。视觉 USD 使用源纹理及 999,983 个三角面，物理层从同一米制扫描中分离约 8.16 万近水平面和 7.39 万车高带面。[地图与资产 SHA](occupancy/kings_hall_map_summary.json) · [Habitat 测试场景和许可](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes) · [Habitat 原项目署名](https://github.com/facebookresearch/habitat-sim#license)

| 场景与运行 | 状态 | 时长 s | 实走 XY m | Drive 状态 XY m | 跟踪 RMSE mm | 终点误差 mm | 最小包络净距 mm | 非支撑碰撞 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TUM 低速 | PASS | 14.100 | 0.960 | 0.955 | 4.29 | 13.70 | 136.08 | 0 |
| King’s Hall 低速 | PASS | 154.800 | 12.500 | 12.439 | 6.26 | 10.91 | 124.43 | 0 |
| King’s Hall 正式 001 | FAIL | 87.117 | 11.429 | 11.372 | 7.20 | 1000.93 | 125.74 | 0 |
| King’s Hall 正式 002 | PASS | 101.733 | 12.499 | 12.439 | 7.37 | 10.64 | 124.82 | 0 |
| King’s Hall 正式 003 | PASS | 101.733 | 12.499 | 12.439 | 7.37 | 10.64 | 124.82 | 0 |
| King’s Hall 正式 004 | PASS | 101.733 | 12.499 | 12.439 | 7.37 | 10.64 | 124.82 | 0 |

正式 001 在第十一段的前向制动预测净距触发 Unknown 安全停车，未抵达终点。随后在最后三个窄路段增加 0.10 m/s 线速度上限，其余路段维持 Phase VIII 的 0.20 m/s。地图、车体、路径和轮关节控制律均复用。三个正式复跑分别在新的 Isaac Sim 5.0.0 进程打开同一 USD。车体由 CPU PhysX 120 Hz 关节力驱动；根位姿仅在初始化写入。三次正式轨迹的 SHA 都是 12bae126bb9ba1c72a61c4ac7aa7e4297aec4f34d3a3f786809179ef9db92a10。每次 12,208 个推进步、12,209 个状态。稳定后 11,608/11,608 个状态有地面支持。左轮、右轮和后支撑的正接触点高度总范围为 −3.73 至 +32.11 mm。使用 Phase VI 全程指标，轮滑移率绝对值 P95 为 0.446。按前行状态重算得到 0.094，前行速度超过 0.10 m/s 时为 0.049。原地转向时使用相同速度比公式，P95 为 1.335。净距是包络至 Free 边界的下界，包含 Occupied 和 Unknown 边界；碰撞和地面支持计数取物理事件日志。[首次正式失败回执](metrics/kings_hall_physx_formal_001.json) · [各次真实轨迹读回与接触](metrics/kings_hall_motion_readback.json) · [高度与滑移分相位数据](metrics/kings_hall_floor_contact_and_slip.json)

TUM 平面物理地面只覆盖重复水平返回支持的单元，独立近地 TSDF 供障碍。King’s Hall 物理层直接采用扫描分离的三角面。两个场景保留 PhysX 的三角面材质索引 0xFFFFFFFF 警告，接触日志中有可验的轮地支持和碰撞计数。[TUM USD](../../../../../fly2twin_work/phase9_20261211/nav_tum_usd_002/tum_patrol.usda) · [King’s Hall USD](../../../../../fly2twin_work/phase9_20261211/nav_castle_usd_001/castle_patrol.usda) · [复现](reproduce.md)
