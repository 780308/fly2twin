# TUM Gaussian 视觉层与 TurtleBot3 动力学

Isaac Sim 6 用 NVIDIA 原生转换器将 T2 全量 906,517 个 SH3 高斯写入 `ParticleField3DGaussianSplat`。独立重开后每个中心与 PLY 完全相等，最大偏移 0 m。采用统一的右手 Z-up 米制和恒等局部变换。真实 TSDF 视觉网格隐藏后仍保留，供相机遮挡几何审计；可靠碰撞另由经过验证的地面和障碍网格负责。配对的 20 个物理 prim 的 schema 和世界变换保持相同，动力学、碰撞、机器人 CAD、控制模型、三态地图和路线来自相同 SHA。 [组合场景证据](receipts/composition_receipt.json) · [组合 USD](../../../../../fly2twin_work/phase9_20261211/visual_t2_tum_usd_002/package/tum_gaussian_patrol.usda)

## 配对物理检查

先冻结实测路线配对门槛，再用独立 Isaac Sim 5 CPU PhysX 进程在 T0 和 T2 舞台各复跑一次。两台账均按同一路线、同一 TurtleBot3、同一轮驱和 120 Hz 执行。两组实走 0.959906 m、14.100 s、1,692 个物理步，辅以 1,693 个回读状态。跟踪 RMSE 为 4.289 mm、终点 13.697 mm、最小扫掠净距 136.080 mm、轮滑比例 P95 0.2585、稳态支撑 100%，正非支撑接触与 guard stop 均为 0。两组完成全部航点并停车。两份轨迹、接触、刚体位姿、地图与事件各自逐字节相同，四项增量均为 0。 [冻结门槛](configs/tum_motion_gates.json) · [配对回执](receipts/motion_pair.json)

## 实测路线的动态对照

固定实拍机位 095 将相同 PhysX 时刻的四条实测刚体位姿用于摆放 Phase VIII TurtleBot3 CAD。T0 的 RGB 来自 TSDF 首命中，T2 的 RGB 来自完整 SH3 Gaussian，基本场景色比较沿用冻结相机。CPU 预渲染在第 112 冻结留出机位与本轮 CUDA 参考相比为 58.99 dB，75,233 个共支持像素的深度差中位数为 2.49 μm。每隔 5 个真实物理步渲染一帧，339 帧逐一全量解码，时长 14.125 s。 [CPU 对 CUDA 验证](receipts/cpu_cuda_camera_comparison.json) · [实拍机位](receipts/robot_survey_camera.json)

- **展示版** 两臂都使用同一个实测 TSDF 的第一表面深度处理遮挡。两边的机器人均在 339/339 帧可见。 [动态对照视频](../../../../../fly2twin_work/phase9_20261211/visual_t2_composite_002/tum_t0_t2_physx_composite.mp4) · [回执](receipts/shared_occlusion_composite.json)
- **诊断版** T2 用自身高斯的期望深度和最小 alpha 0.60 处理遮挡。T2 共有 27/339 帧完全遮住机器人，T0 则 339/339 帧可见。该差异来自用于画面遮挡的近地面深度，并未出现在配对物理轨迹里。 [诊断视频](../../../../../fly2twin_work/phase9_20261211/visual_t2_composite_001/tum_t0_t2_physx_composite.mp4) · [回执](receipts/strict_occlusion_composite.json)

这些 MP4 的机器人状态来自真实 PhysX 求解器，画面使用离线深度遮挡合成。Isaac Sim 5 容器可执行同一组合舞台的 CPU 物理，原生 Gaussian 视口适配来自 Isaac Sim 6。独立原生采集入口会核对每帧相机和求解器状态，并在首帧切换 Gaussian 可见性验证渲染确实看见高斯层。 [Isaac 6 原生采集入口](../../../../scripts/phase9/visual/isaac_capture.sh)

## 工程组扩展路线

另用工程组 1.517112 m 实走路线和其原有配对 PhysX 轨迹，合成相同 TSDF 深度遮挡的 T0/T2 对照。工程组两次求解的四刚体、路径和接触哈希一致，因此相同求解位姿同时用于两臂的 CAD。移动使用 2,407 个实测物理步和 2,408 个回读状态。实拍 275 和 094 的互补观测覆盖全部 41 个路线抽样位姿。影片按第 448 物理步切换机位，实际取第 450 步作为第二镜首帧，物理步仍以固定间隔连续取样。482/482 帧完整解码，两边的机器人 482/482 帧可见，时长 20.083 s。 [扩展路线视频](../../../../../fly2twin_work/phase9_20261211/visual_t2_eng_composite_001/tum_t0_t2_physx_composite.mp4) · [第一机位](visual_comparison/motion/engineering_start_view.webp) · [第二机位](visual_comparison/motion/engineering_second_view.webp) · [两机位与逐帧回执](receipts/engineering_composite.json) · [工程组物理配对](receipts/engineering_motion_pair.json)

## Isaac Sim 6 原生动态采集

**BLOCKED。** 三次均只针对严格图 0.960 m 短程。首次补齐 Isaac 脚本的依赖路径后，第二次在 RTX PRO 6000 的 Vulkan renderer 启动、Gaussian 舞台打开、相机 095 配置和第 0 步刚体状态回读之后，由 `wait_for_rendered_frames` 返回超时。第三次将 640 × 480、24 FPS 下调到 320 × 240、12 FPS，跳过渲染通知等待，直接请求 viewport 输出，`capture.wait_for_result()` 仍超时。两次均从 4,455 MiB 实际空闲显存开始，0 张原生 PNG。证据只定位到当前无窗口 Isaac Sim 6 的 RTX 视口采集阶段。相同场景的原生 Gaussian USD 数据重开、Isaac Sim 5 的严格图和工程图 CPU PhysX 配对，以及离线动态合成，各有独立通过的回执。 [尝试汇总](receipts/native_capture_trial.json) · [渲染通知超时](receipts/native_002_exception.txt) · [直接捕获超时](receipts/native_003_exception.txt)
