# Fly2Twin Phase V 实验报告

**S20 九楼扫描场景通过运动学巡航；outdoor1 本次 RGB 增密未通过收益门；Windsor 完整资产已公开。** 本阶段复用 Phase II–IV 基线，技术签收与使用者的个人学习考核分别记录。工作分支为 `research/phase5-data-coverage-robot-patrol-2026-12-08`。 [实验登记](experiment_registry.csv) · [科学签收](scientific_signoff.md) · [独立复核](independent_review.md)

## 九楼机器狗巡航

运行 `p0_patrol_01` 使用真实 S20 九楼的 Livox 扫描、897 个 FAST-LIO 位姿与 IMU 重力观测。地图是 0.1 m 米制格，共 1,512,000 个体素，244,958 个 free、72,047 个 occupied、1,194,995 个 unknown。两类禁止区域均参与膨胀与连续净距检查。高度、坡度等图层保留观测有效域；真实台阶高度未知。九楼 RGB 与 LiDAR 的外部标定仍未过门，原 RGB 照片另行展示。机器人采用配置可读的 provisional 参数化机身，并以安全余量 0.05 m 规划。[坐标证据](P0_robot_patrol/scene_coordinate_audit.md) · [代理与工具审计](P0_robot_patrol/robot_asset_audit.md)

| 实际执行 | 完成 | 实际轨迹长 | 机身包络至占据或未知区域的最小净距下界 |
|---|---:|---:|---:|
| 闭环，5 个航点 | 1/1 | 9.188 m | 0.2593 m |
| 四条预置挡块替代路径 | 4/4 | 4.829、2.658、2.012、5.667 m | 0.0511、0.0525、0.0737、0.0525 m |
| 实测窄道 | 1/1 | 2.568 m | 0.0666 m |

闭环耗时 46.77 s，模拟器回读的起终位置差 0.445 mm、航向差 0.000735 rad。六次成功执行共 3,781 次机身重叠查询、3,401 次连续平移扫掠、15,124 次地面探针；碰撞 0，地面命中 15,124/15,124。已占据目标 4/4 拒绝，未知目标 4/4 拒绝；封死的目标不可达，强制扫掠命中人工挡板。最紧案例距安全门限只多 1.1 mm，这个余量只对本场景模型与代理成立。

控制器读取 CPU PhysX 中的真实模拟状态更新运动学目标。人工封路在各次启动前注入，四足动力学、实机步态与在线传感器检测重规划尚无验证。从新进程独立加载导出 `scene.usdc`，六条轨迹逐字节重现。项目提供一键脚本、可离线打开的 HTML、33.65 秒 MP4、场景、地图与路线。 [一键复现](P0_robot_patrol/reproduce.md) · [失败用例](P0_robot_patrol/failure_tests/results.csv) · [回放与视频位置](P0_robot_patrol/sim/README.md)

## outdoor1 的 RGB 增密

`p1_rgb_01/A2_s42` 从原始 ROS1 bag 左目消息核对帧号、时间与 JPEG。停车区 20 个候选中 6 个具备训练资格，按冻结顺序选入 946、961、942、945；近地面 14 个候选均在保护或评价区。两处的插值漫游相机在 8.70 s 与 60.83 s 没有同机位真实 RGB，因此误差以下述固定开发相机 ROI 作为代理；同步漫游另作直接目检。原始传感器时间另列，无原生视频 PTS。[候选身份](P1_s20_rgb_coverage/candidate_frames.csv) · [冻结协议](P1_s20_rgb_coverage/experiment_design.md)

| 八个固定开发视角 | PSNR | SSIM | LPIPS ↓ | 点投影覆盖 |
|---|---:|---:|---:|---:|
| A1，历史 80 RGB / 55 深度 | 10.874 dB | 0.54754 | 0.58819 | 29.52% |
| A0，历史 80 RGB / 80 深度 | 15.747 dB | 0.63333 | 0.48151 | 54.46% |
| A2，84 RGB / 同 80 深度 | 15.025 dB | 0.62224 | 0.50843 | 54.46% |

A2 原始深度、融合云、原相机、起始 Gaussian 与 2,000 步总预算固定，新增 RGB 的深度有效掩码为零。95/2,000 次更新使用新增 RGB；训练内部计时 22.16 s，导出 698,817 个 Gaussian。至少两个训练视角支持的稀疏 SfM 轨迹从 21,918 增至 22,537，冻结融合云对后四相机的投影覆盖仍为 56.22%。两种覆盖各有不同分母。

停车区 ROI MAE 增加 0.54%，近地 ROI 增加 26.05%；全图 PSNR 降低 0.722 dB，LPIPS 增加 0.02692。停车区车列仍模糊，近地污迹加重。近地段没有直接新加训练图，该处测到的是另一段增密后的跨区域变化。保留 A0；第二种子和 A3 均按条件停止，RGB+额外深度相对 RGB-only 的差值未知。几何结论限于可见覆盖。 [区域表](P1_s20_rgb_coverage/roi_metrics.csv) · [完整结果及同步视频](P1_s20_rgb_coverage/results.md)

## Windsor 导师公开展示

[独立 HTTPS 展示](https://780308.github.io/fly2twin/showcase/windsor/) 提供高斯、融合点云、网格命中查询、同机位 2k/15k 对比、漫游和完整下载。主资产沿用 512×288、15k、seed 42；22 个参与过 SfM 的开发相机在统一 1024×576 栅格平均 PSNR 23.975 dB、SSIM 0.7067、LPIPS 0.2946。面积、长度和控制器性能不可由该任意尺度模型直接推出。

GitHub Pages 存放网页，完整资产由公开 HTTPS 对象存储提供。独立匿名浏览器操作了 669,540 个 Gaussian、真实点云和 116,346 面网格，720 帧视频可播放和定位。9/9 项公开下载共 211,123,411 字节，逐件与本地 SHA-256 一致；原周报的 Git 子树保持原有哈希，公开访问返回 200。[视频和模型直链](P2_windsor_showcase/public_links.md) · [浏览器证据](P2_windsor_showcase/browser_validation.md) · [部署审计](P2_windsor_showcase/deployment_audit.md)

## 个人学习和阶段收口

课程包含 10 个模块、30 题以及 A「像素到 Gaussian」、B「巡航判断」、C「指标判断」三项操作任务。十九次 CLI 回放和课程链接核对已完成。用户尚未作答，因此已判通过模块 0/10，实践通过 0/3，十个模块均待本人举证。七门必修均须达到 3/4；07–09 按用途选学。第一项可直接用冻结 Windsor 真实像素开始。 [课程](P3_teaching/curriculum.md) · [实践 A](P3_teaching/hands_on/A_pixel_to_gaussian.md) · [学习台](P3_teaching/learning_dashboard.md)

| Gate | 本轮状态 |
|---|---|
| 0 | 已审计 Phase II–IV 及本地历史输入，Phase IV 的 2,978 项 SHA 通过。 |
| P0-A、B、C、D | 通过。范围为九楼米制、模拟器位姿反馈下的运动学与几何碰撞。 |
| P1-A、B | 通过执行验收；A2 的效果未达阈值。 |
| P1-C | 预先指定的条件未触发。 |
| P2 | 公开发布、匿名交互和完整下载通过。 |
| P3 | 技术材料通过，个人学习考核 pending。 |
| Final | 科学与独立技术签收分别留档，个人评分保持开放。 |

从本工作树根目录运行 `sha256sum -c study/phase5/2026-12-08/artifacts.sha256` 核对仓库材料。服务器产物就位时可同样验证 `server_artifacts.sha256`。项目完整回归为 151 通过、1 因缺少本地参考数据跳过。[阶段执行日志](PHASE5_EXECUTION_LOG.md) · [仓库清单](artifacts.sha256) · [服务器清单](server_artifacts.sha256)
