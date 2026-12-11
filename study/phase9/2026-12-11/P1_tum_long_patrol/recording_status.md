# King’s Hall 原生巡航与逐帧验收

正式片已通过完整解码。101.767 秒、1920 × 1080、30 FPS，来自同一次 Isaac Sim 5.0.0 原生视口录制和 CPU PhysX 120 Hz 求解。实际平面行程 12.499 m，Drive 状态累计 12.439 m，零非支撑碰撞，轨迹 SHA 与三次正式 CPU 运行完全一致。[原生主片](../../../../../fly2twin_work/phase9_20261211/nav_castle_media_001/kings_hall_long_range_robot_patrol.mp4) · [执行结果](route_design.md)

正片开头显示计划路线，接近 5 秒切到第三人称跟拍。约 45 秒切到更宽的镜头。末尾俯视的绿线来自已求解轨迹。首帧仍在加载扫描纹理，约 1 秒处可见清晰地砖。连续跟拍每八帧重定位一次机位，车身和轮子的物理求解持续到末尾。[分镜解码截图](metrics/kings_hall_video_readback.webp)

三段视频各 3,053 帧，媒体时间戳从 0 到 101.733 秒逐帧连续，覆盖 PhysX tick 0–12,208 且每四步取一帧。原生画面与该物理步的姿态最大差为 0，Hydra 机位矩阵最大元素差为 1.07 × 10⁻¹⁴。未出现机器人中心被场景扫描面遮挡或落到画外的接纳帧。344 次陈旧矩阵尝试在录制时重试，最终写盘的 3,053 帧均通过相同门槛。俯视版从真实求解轨迹读出各帧位置，技术版将同一轨迹图和速度、净距及物理步数叠在原生视口画面上。[俯视版](../../../../../fly2twin_work/phase9_20261211/nav_castle_media_001/top_down_long_route.mp4) · [技术叠加版](../../../../../fly2twin_work/phase9_20261211/nav_castle_media_001/technical_route_overlay.mp4) · [轨迹 CSV](../../../../../fly2twin_work/phase9_20261211/nav_castle_media_001/trajectory.csv)

第一次录制在 tick 0 缺少同目录模块导入，未接纳帧。第二次录了 315 帧，按当时速度推算将超过 4,200 秒的进程上限，主动停止。第三、四次分别保留 396、565 帧，移动机位每帧的陈旧矩阵重试使预计时间超过各自超时。第五次录制在每八帧重定位和 12,000 秒上限下完成。12 帧俯视/技术编码 smoke 只用于核验编码入口，也保留在工作盘。[运行登记](run_registry.csv)

[轻量媒体回执](metrics/video_receipt.json) · [有每帧 PTS、PhysX tick、Hydra frame 号和 PNG SHA 的完整回执](../../../../../fly2twin_work/phase9_20261211/nav_castle_media_001/video_receipt.json) · [原始逐帧账本与求解日志](../../../../../fly2twin_work/phase9_20261211/nav_castle_record_005) · [三段视频与原始记录的 SHA](server_evidence.sha256)
