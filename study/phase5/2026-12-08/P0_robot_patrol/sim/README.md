# 仿真执行与读回

Isaac Sim 5.0.0 CPU PhysX 读取 USD，以运动学刚体的回读状态驱动下一步速度指令。6/6 次执行通过。3,781 个机身重叠采样和 3,401 次连续平移扫掠均无碰撞，15,124/15,124 次虚拟足端探针命中拟合地面。 [PhysX 原始执行回执](physx_execution.json) · [逐路线指标](../patrol_routes/run_metrics.csv)

![在 Chromium 离线回放中拖动闭环时间轴，左侧为俯视导航栅格，右侧为 LiDAR 斜视和回读轨迹](closed_loop.webp)

独立子集仅挂载 6 个本轮文件，重开并复跑后 6/6 条轨迹与首次运行 SHA-256 一致。Chromium 离线验证 15 个交互用例与 MP4 播放。视频 1,280 × 720、673 帧、33.65 秒，FFmpeg 完整解码。 [独立重开](independent_reopen.json) · [浏览器](browser_receipt.json) · [视频](video_receipt.json) · [本机视频](../patrol_demo.mp4) · [本机 HTML](../../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/index.html)
