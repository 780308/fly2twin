# Phase XIII · 从室内 RGB-D 构建有视觉与物理依据的机器人场景

[个人学习入口](learn/README.md)　·　[事前方案](protocol.md)　·　[任务状态](STATUS.md)　·　[运行清单](runs.json)

首轮接线已在原场景验证照片独立构建、实际轮驱及首段机载观测。完整跨场景判断等待正式对照。第一批数值和文件摘要见 [fr1/run_001](evidence/fr1_pilot.json)。

| 检查 | 本轮实测 | 限制 |
|---|---|---|
| 首个照片包 | 4 个阶段进程时间共 52.967 s，完整冷启动到路径集合 64.487 s。六阶段无缓存，重开独立执行 5.979 s | 服务器环境预装，初次版本未包含机载阶段 |
| 轮驱 | 1.517112 m，最小净距 145.09 mm，稳定后支撑 2287/2287，非支撑碰撞与保护停车均为 0 | 仿真真值定位，只计一次物理样本 |
| 机载回放 | 追加阶段 3.017 s，核对 2408 个物理状态，输出 602 个相机请求和 9 个试拍画面 | 仿真后回放，未用图像控制 |

```bash
python3 -m scripts.phase13.lesson pixel
```

个人练习从[A 路径的一帧](learn/02_coordinates.md)开始。图像、运动与指标均有各自的分母。原始数据由 TUM RGB-D Benchmark 的 J. Sturm、N. Engelhard、F. Endres、W. Burgard、D. Cremers 发布，授权 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，相应图片为重建渲染。
