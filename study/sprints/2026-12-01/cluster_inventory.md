# E00 集群盘点与调度验收

2026-12-01，主控 `ubun`，工作树 `fly2twin_sprint_20261201`，基线 `69a38c381083ea61867e6cf852be31ff2521485a`。**本机闭环通过，远程闭环阻塞。** 6000 本机成功执行 CPU、CUDA 张量与 gsplat 渲染反传，并经 rsync 回收。两台标称工作节点的 SSH 与 rsync 样本为 0/2，继续使用本机串行降级。

## 节点与网络

| 节点 | 已验证结果 | 资源状态 |
| --- | --- | --- |
| RTX PRO 6000 主控 | `ubun`，IPv4 `192.168.8.213`，本机调度实测。 | 1× RTX PRO 6000 Blackwell，SM 12.0，97,887 MiB，驱动 580.142。 |
| 标称 8× RTX 4090 | `10.25.64.22:22` 直连 TCP 超时。经 Bastion 在 SSH banner 阶段超时，SSH 和 rsync 退出 255。 | GPU 数量、进程、环境、权重、磁盘、时区均未知。 |
| 标称 8× RTX 5090 | `10.25.64.20:22` 直连 TCP 超时。经 Bastion 在 SSH banner 阶段超时，SSH 和 rsync 退出 255。 | GPU 数量、进程、环境、权重、磁盘、时区均未知。 |

`100.66.1.8:22` 的 Bastion 从 6000 直连 TCP 超时，退出 255。三个地址的系统路由均经默认网关 `192.168.8.1`。本机原配置仅定义 GitHub 别名，也没有看到 SSH Agent。复现用独立配置加入计划给定的三个别名、6 秒连接超时和严格主机指纹检查，以 `ssh -F` 使用它。主目录配置和权限维持原样，`~/.ssh` 为 700，`config` 为 600。本机环回 SSH 用系统可读的主机公钥核实身份后到达认证层，现有非交互凭证未能登录。未发现 NFS、CIFS 或 SSHFS 等远端共享挂载。 [SSH、路由和 rsync 日志](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/network)

恢复远程工作需要 6000 或经验证的用户侧编排端能连接 Bastion 的 TCP 22，再通过 Bastion 到两台节点的 TCP 22，随后验证主机指纹并使用已授权的非交互身份。如果由用户电脑提供可达的编排端，可在该端复用控制器。建立连通性后再盘点两节点并重跑 CPU、GPU 和传输探针。两个节点之间的共享路径和时钟偏差待实测。 [调度手册](cluster_setup/README.md)

## 主控资源

| 类别 | 本轮检查 |
| --- | --- |
| 主机 | Ubuntu 内核 6.8.0-117，Intel i9-14900K，32 逻辑 CPU，125 GiB RAM、约 103 GiB available。根盘 ext4 剩余 179 GiB，`/data` ext4 剩余 98 GiB。时区 Asia/Shanghai，NTP 已同步。 |
| GPU | UUID `GPU-5a792e18-40f8-49ab-96c5-7bddf4a77dba`。正式探针起始空闲 6,524 MiB，VLLM 进程占 90,696 MiB，设备 30 °C、利用率 0%。机内驱动显示 CUDA 13.0 支持，PyTorch 实际运行时是 CUDA 12.8。 |
| 主控工具 | `/usr/bin/python3` 3.10.12，`/usr/bin/rsync` 3.2.7，`/usr/bin/scp`，`/usr/bin/flock` util-linux 2.37.2。未在当前 PATH 发现 tmux。后台采用 Python 独立 session 和文件锁。 |
| 项目运行环境 | `fly2twin_work/environment/native/bin/python` 3.11.16，Torch 2.7.0+cu128，gsplat 1.5.3，fused-ssim 0.0.0，pycolmap 4.2.0。独立环境还盘到 `p1_3dgs`、`pgsr_r0` 和 `vidmap-py310`。本轮选用的 native 解释器中未找到 Open3D 及 Omega 包。 |
| 相机与媒体工具 | 加载 Truck 环境后，`s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin` 内的 COLMAP 4.1.0（CUDA）、FFmpeg 9.0.1、nvcc 12.9.86 与 Ninja 1.13.2 可查询。当前 PATH 未找到独立 GLOMAP 命令。 |
| 仿真资产环境 | Docker 客户端/服务端 29.5.2；`isaac-sim-5.0.0-turbovnc:local` 镜像已存在，盘点时对应容器正在运行。另盘到 `sonichead-v1ros2:latest` 镜像；在所查宿主路径未发现 ROS 和 TurboVNC 独立安装。本轮只验证 Docker 盘点，Isaac Sim 程序启动与场景读入待测试。 |

绝对路径、版本命令、GPU 进程和挂载就地记录。Truck 历史工作树 `fly2twin_truck` 的 HEAD 是 `f25cb8aeee06c49dd95d85be5f0450af6edb788f`。已有数据索引在同级 `fly2twin_work/data/data_inventory.json`，Truck 派生产物在 `fly2twin_work/truck/`。E00 只用新生成的小输入，未分发场景或模型。 [系统盘点](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/local-system.log) [工具链盘点](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/local-toolchain.log) [数据索引](/home/dongxianghong/projects/fly2twin_work/data/data_inventory.json)

已重算原版 VGGT-1B `model.safetensors` 的 SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`，5,026,367,224 B，与原下载记录一致。LPIPS 所需 AlexNet 权重 244,408,911 B，SHA-256 见清单。Omega 官方固定版本预计 4,576,706,117 B，11 月 30 日接入记录为 HTTP 401 `GatedRepo`，该次无可用缓存；本轮无 Omega 推理。 [权重哈希](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/cached_weights.sha256) [原版下载记录](/home/dongxianghong/projects/fly2twin_work/models/vggt-1b-860abec/weights.json) [Omega 历史接入记录](/home/dongxianghong/projects/fly2twin_work/environment/truck/depth/omega-access.json)

## 本机任务与回收

| 作业 | 实测结果 |
| --- | --- |
| `E00-cpu` | 退出 0，8.058 秒。整数平方和 333,383,335,000，16,777,216 B 样本。回收 2/2，独立 `sha256sum -c` 通过。 |
| `E00-gpu-render` | 退出 0，4.612 秒。CUDA 矩阵运算和 8,386,560，gsplat 两高斯生成 32×32 RGB，最大 alpha 0.782883，中心梯度范数 0.00469672。回收数值 JSON 和 PPM 2/2，独立 `sha256sum -c` 通过。 |
| `E00-disconnect` | 单独启动 CLI 调用结束后，新进程仍查到 `RUNNING`。同一 supervisor 进程的 PPID 为 1，并拥有独立 session；随后用新调用回收成功。 |
| `E00-retry` | 人工指定失败命令退出 17。回收记录证实两次尝试均保留退出 17，第三次启动被重试上限拒绝。 |
| 回收验证 | 篡改产物、状态 task ID 和作业卡 attempt 均被拒绝。保留原已验证版本。错误的输入文件哈希返回 75，产物为 0。 |
| 会话与锁验证 | 模拟本任务 supervisor 消失时，仍活动的子进程令状态为 `ORPHANED_ACTIVE`，拒绝重试。子进程退出后成为 `LOST`，新尝试成功回收。锁持有测试使用隔离副本并在任何 GPU 工作前返回 75。本机配置已指向 Truck 和 E01 的共同锁。 |

GPU 探针任务申请峰值 1,024 MiB，按启动空闲 6,524 MiB 的 80% 计算上限约 5,219 MiB。9 次采样显示最低空闲 5,844 MiB、最高 31 °C，按设备采样约增加 680 MiB，比仅 PyTorch 报告的 22 MiB reserved 更接近实际准入成本。短作业的 nvidia-smi 利用率采样均为 0%。首两次准备期间触发本机 gsplat 扩展 JIT，结束本任务的编译进程后，正式探针从已验证的本机 SM 12.0 扩展快照加载。扩展快照 SHA-256 `41e70c7dd99861c29be6818b5f167f119be7a15a55102545060a13d187e419a6`。该做法验证固定扩展的算子执行，冷编译验收留待有相应工具链的节点。本机探针合计花费 GPU 约 0.03 小时，E00 证据与产物约 0.17 GiB。 [CPU 回收回执](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/E00-cpu-collected.json) [GPU 回收回执](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/E00-gpu-render-collected.json) [GPU 数值](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/controller/tasks/E00-gpu-render/collected-attempt-1/artifacts/gpu_probe.json) [GPU 设备采样](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/controller/tasks/E00-gpu-render/collected-attempt-1/gpu_samples.json) [首次编译记录](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/node/E00-gpu) [断开与重试记录](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/controller-verify.log) [回收、进程与锁校验](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/controller-hardened-verify.log) [最终任务卡版本验证](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/controller-final-schema.log)

可打开控制器回收目录里的 `two_gaussians.ppm` 查看两个高斯。调度手册的本机命令可复现 16 MiB 样本和回收端校验，并在另开终端查询后台状态。Day 2 可继续在 6000 串行使用本机已验证路径。远程工作节点加入前，需实际通过连接、节点环境、CUDA 与 gsplat、断开重连、退出码及 SHA-256 回收。 [当前控制器任务表](/home/dongxianghong/projects/fly2twin_work/sprint_20261201/E00_cluster/controller-ledger.json) [调度手册](cluster_setup/README.md)

## 计划第 7 天复验

主控使用同一 SSH 配置重新尝试：堡垒机 TCP 22 超时，4090/5090 经它连接均在 banner 阶段超时，未到认证。主机再次通过独立子进程、查询状态和 rsync 回收。第一次提交遭遇开发工作树存在跟踪改动，退出 75；随即在独立干净检出 a2220fe 提交同一 CPU 探针，退出 0，2/2 件文件收回且通过指纹检查。两份检出分别保留。本机 Isaac Sim 5.0.0 镜像的静态碰撞和 USD 已有第 6 天的实测。[本轮 SSH](../../../../fly2twin_work/sprint_20261201/day7_closure_01/ssh_recheck.json) · [本机成功回执](../../../../fly2twin_work/sprint_20261201/day7_closure_01/scheduler_clean_receipt.json) · [Isaac 逐射线结果](../../../../fly2twin_work/sprint_20261201/d6_isaac_04/isaac_probe.json)
