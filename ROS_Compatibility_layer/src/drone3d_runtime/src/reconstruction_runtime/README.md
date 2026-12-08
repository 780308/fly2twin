# 公共运行时

`drone3d_runtime` 由 catkin 安装，供 ROS 核心包及 Omega 工作进程使用。Python 模块可在 CPU 环境运行。模型权重由调用方提供绝对路径和 SHA-256。

## Omega 结果校验

校验器在 CPU 上检查 VGGT-Omega 的重建结果，无需 ROS、CUDA 或模型权重。Omega 目录下的同名脚本保留兼容入口。[结果校验器源码](result_validator.py)

`predictions.npz` 包含六个 float32、C-order 数组。它们分别是 `images`、`depth`、`depth_conf`、`extrinsic`、`intrinsic` 和 `world_points_from_depth`。每个数组保留 batch 和 frame 轴，`extrinsic` 为 world-to-camera。校验器检查数组形状、有限值、相机参数、深度反投影一致性和 manifest 输入顺序，并按调用参数检查 GLB。

## GPU 进程锁

`drone3d_resources` 提供进程间 GPU 锁。默认锁文件为 `/tmp/drone3d-gpu-<uid>-0.lock`。跨容器部署需共享同一个锁文件和 UID。

在 ROS 工作空间运行 `catkin_make run_tests` 可执行运行时测试。
