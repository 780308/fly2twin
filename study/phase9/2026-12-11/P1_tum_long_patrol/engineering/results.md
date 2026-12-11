# Freiburg1 Room 工程通行图与 T0/T2 配对实跑

**在同一米制场景内，已有实测通行路线由 0.960 m 扩展到 1.517 m（+58.0%）。** 工程图复读 1,268 张 640×480 原始 Kinect 深度，新增 33 个有重复证据的 5 cm Free 格，将最大可通行机器人中心连通域由 69 格扩大到 95 格。2,358 个原 Occupied 全部保留，未填补地面空洞。新路线为实际测量支撑的室内局部路线，仍未达到 10 m。 [验收门](gate.md) · [地图分母](map_summary.json) · [路径与中心连通域](route.json)

## 深度和地面的证据

Freiburg1 Room 的原始深度按 5,000 单位/m 解码，在深度 Header 用独立动捕位置线性插值和旋转 SLERP 配姿，与冻结调查坐标及相机内参一致。1,360 个深度索引中，1,359 帧动捕包夹有效，其中 91 帧冻结评价深度保持留出。运行从严格图周围选出 4,058 个待核验 Unknown 列，每个 5 cm 格以五个连续高度片覆盖调查地面上方 25–215 mm。每一帧投影各片八个角，用整个像素包围矩形保守检查全部原始深度，矩形中每个像素必须有效并比片最远角远至少 12 mm。地面支撑来自原始反投影的近地回波和四邻域法向，局部坡度 ≤15°，每个支撑帧至少 4 个点。要求自由列与地面各有至少 3 帧，且不得出现三帧重复的低位非地面回波。191 列有足够自由视角，其中 182 同时具地面支持，149 列被新增非地面回波否决。 [逐帧与逐格记录](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_map_001)

33 个新增 Free 格中，14 个此前缺三帧重复地面支撑，本轮用原始深度重新验证并加入原 0 m 调查平面的碰撞面片。地面三角形由 9,708 增至 9,736，TSDF 障碍三角形数保持 39,722。这里的地面碰撞统一沿调查平面近似，格内实际高度和倾角已单独保留。连续补洞为 0 格，依赖补洞的路径长度为 0 m。原严格图各文件独立保留。 [T0 组合回执](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_t0_assets_002/package_receipt.json) · [配对读回](pair_readback.json)

## 路线和逐步结果

计划折线长 1.534 m，依次经过 (−1.575, −1.025)、(−1.225, −0.325)、(−0.475, −0.275) m，起终点净位移 1.331 m，38 个四邻域图路径中心格全部唯一。以旧图对同一实际轨迹逐段重算，0.356 m 实走轨迹的扫掠净距低于旧图的 0.120710678 m 门，旧图该路线最小余量 0.0561 m。工程图上的解析重算最低为 0.145521 m，现有守卫采样下界为 0.145092 m。 [严格图与工程图对照](strict_vs_engineering.webp) · [路径全域图](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_route_002/coverage_route.webp)

| 验收指标 | T0 · TSDF 视觉 | T2 · 原生 SH3 Gaussian |
| --- | ---: | ---: |
| PhysX 实走 XY／仅 drive 相位 | 1.517112／1.508925 m | 1.517112／1.508925 m |
| 时长／120 Hz 状态数 | 20.058 s／2,408 | 20.058 s／2,408 |
| 航点／guard stop | 2/2／0 | 2/2／0 |
| 非地面正冲量接触 | 0 | 0 |
| 跟踪 RMSE／终点误差 | 6.055／13.800 mm | 6.055／13.800 mm |
| 静止末半秒峰值线／角速度 | 0.000778 m/s／0.007123 rad/s | 0.000778 m/s／0.007123 rad/s |
| 稳定后地面支撑 | 2,287/2,287 | 2,287/2,287 |
| 滑移绝对比值 P95 | 0.22503（4,044 个轮样本） | 0.22503（4,044 个轮样本） |

两次仿真独立启动，运行入口的 dry 模式禁用 GPU 和画面捕获，控制限速为 0.10 m/s。配对的地图、碰撞、重力、模型、路线和控制输入字节相同，实测轨迹和接触也逐字节相同。T2 保留 906,517 个完整 SH3 高斯，无碰撞 API，经过 USD 重新打开和读回；T0 使用已注册 RGB-D TSDF 网格作为视觉层。桌面查看可打开两 USD，工程路线的 CPU 实测证据来自各自原生 PhysX 记录。日志保留与此前相同的三角网格内部面索引警告。 [配对差值与验收](pair_readback.json) · [USD 读回](usd_readback.json) · [T0 物理](t0_physics.json) · [T2 物理](t2_physics.json)

- 在 Isaac Sim 打开 [T0 场景](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_t0_assets_002/tum_patrol.usda) 或 [T2 场景](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_t2_assets_002/tum_gaussian_patrol.usda)。T2 原生高斯显示需支持该 USD 类型的 Isaac Sim 6 渲染器；此处实际采用 Isaac Sim 5 CPU PhysX 比对动力学，T2 高斯仅作为视觉层装载。
- 查看 [T0 轨迹](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_t0_physx_001/trajectory_tum_patrol.csv)、[T2 轨迹](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_t2_physx_001/trajectory_tum_patrol.csv) 和 [统一复跑入口](reproduce.md)。目前最大中心连通域仍局限于一个 2 m 区域分块，10 m 长程路线的测量覆盖条件尚未满足。
