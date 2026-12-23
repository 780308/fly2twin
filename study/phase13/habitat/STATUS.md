# Habitat-GS 实验记录

## 2026-12-23 初查和承诺

负责 Phase 13 §4.3 的静态样例、官方导航模块复现及 TUM 自建资产对照，并同步更新 [中文练习](../learn/04_habitat_gs.md)。本轮记录在 `/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/habitat/run_001/`。历史资产只读。新增存储至多 25 GiB，全盘保留至少 50 GiB，编译并发至多 6。GPU 工作交给主代理调度。命令、PID、退出码、耗时及日志写入运行目录，保留首次失败和恢复证据。

在用户目录及 `/opt` 查找已有 Habitat-GS、PathFinder 和 Recast。仅查到既有文档快照 `s20_work/method_baselines/source_audits/gs_baseline_selection_20260926/zju3dv__habitat-gs/`，其中只有 README 和 LICENSE。上游 HEAD 与计划的版本均为 `3cbb7d3bba0a8b1b52fa377275b516f36bd38e10`。仓库 PRL v1.0 允许学术、教育和个人使用。组织项目使用有单独的注册条款。本轮运行用于个人学术评估。样例数据卡标注 Apache-2.0。代码与样例的来源及许可单列。

服务器预检读取到 231 GiB 可用磁盘、32 逻辑 CPU、NVIDIA RTX PRO 6000 Blackwell 97,887 MiB 显存及 4,425 MiB 空闲，驱动 580.142。系统默认 PATH 缺少 CMake 与 nvcc。先拉取固定文本源码和必要依赖，确认完整包和仅导航组件两条隔离构建路径。样例从发布数据中选择一套小规模静态场景，先查询已有 NavMesh，再尝试无头高斯 RGB-D。TUM 暂待 A 路线提供冻结路径与资产引用。

## 2026-12-23 已执行

| 层级 | 本轮结果 | 证据 |
| --- | --- | --- |
| L1 | 完成论文图 3、Viewer、相机数据、网格生成与 PathFinder 走读 | [中文章节](../learn/04_habitat_gs.md) |
| L2 CPU | 发布的 scene64 两条路径 1.040883/2.874709 m 逐值一致，抬高目标 10 m 的负对照不可达 | `static_nav/verification.json`，PID 1988186、退出 0、18 ms |
| L2 CUDA | 两个新进程分别生成三组 320×240 官方高斯 RGB-D，每帧均返回 76,800 个有限正深度。单场景复跑逐文件一致 | `scene64_rgbd/report.json`，PID 1993750、退出 0、3.413 s；`scene64_rgbd_reopen/report.json`，PID 1994207、退出 0、2.472 s |
| L3 TUM 开发 | 原碰撞层 49,458 面，输出 4 岛/3.792 m²；原起终点合法且有路 9/44，经吸附存在路线 44/44 | `tum_dev/receipt.json`、`tum_dev/paths.json`，PID 1987068、退出 0；`tum_dev_reopen/paths.json` 逐字节一致 |
| L3 TUM 共用扫掠 | D 的 9 条候选基本足迹有 7 PASS、2 UNKNOWN；含净距有 4 PASS、3 BLOCKED、2 UNKNOWN | `physical/run_001/fr1_dev_final/summary.json` 和 `paths.json` |
| L3 TUM 相机资产预检 | 真实 TUM 碰撞与相机姿态原样输入，合成 4 个 SH3 高斯检验旋转、写出及导入。用独立网格渲染资产配置在 CPU 重开碰撞和 TUM NavMesh | `tum_package_preflight/receipt.json`、`logs/tum_package_cpu_reopen.log`、`logs/tum_collision_nav_cpu_reopen.log`。实际 TUM 3DGS 观测待本轮模型 |

D 导航采用官方未改动的 PathFinder 和 Recast/Detour，隔离适配编译不使用整套模拟器。完整模拟器只打构建补丁。TUM 导航实际工程时间 0.190 s，其中 NavMesh 烘焙和重开查询分别为 0.02465/0.00485 s；未计源码下载、开发、编译及 A 上游构建。样例首场景初始化 1.076 s，三个调用耗时 13.17、1.06、1.13 ms。样例重开初始化 1.042 s，调用耗时 6.22、1.02、1.11 ms，三次观测样本不足以报告稳态性能。仅记录启动空闲 4,425 MiB，未测本进程峰值显存。完整运行目录约 1.9 GiB。

首次故障和处理顺序为 Recast 子模块 Git TLS 中断后用固定地址拉取归档并保留重试、独立构建缺 Sensor 配置和 Magnum GL 声明后从官方模板生成并补充头文件、完整构建关闭 Assimp 后 Python 插件表仍引用 Assimp、CUDA 缺 cuRAND 头及 GS 导入需要 Assimp 中的固定 miniz 单头。结束后的 `jobs.jsonl` 可定位原错误和耗时。完整源码与必要子模块的递归获取用时 456.93 s（含起初下载和依赖重试），隔离完整包的三个编译尝试各 24.45、87.67、75.73 s。

学院公开样例的语义配置缺失导致官方输出语义警告。本轮只创建 RGB 和深度传感器。场景复跑配置删去其他未下载场景的索引，保留发布的 scene64 NavMesh 和高斯相对路径。D 仅作为导航表示差异和可移植性诊断。先保持 A 通行证据要求，当前没有用独立实测验证所有开发短段，也没有把导航决策称为轮驱通过。动态 avatar、策略泛化与性能扩展性未评测。

同场景共用检查器首次复查发现支撑三角面布尔并集的小数网格裂缝。已改引更正且保留中间残差原因的 `fr1_dev_final`。修正前后 A 和 D 各自产生的路径数量及长度均一致，D 扫掠的未知分母降为 2，早先的 3/9 基本足迹通过率只留作故障记录。更正后的摘要 SHA-256 为 `72b1761c8eaf7b856af361dabe1348587c894ae3f4a67ff0daf06c67ab24f276`。

空目录重新编译导航组件后，scene64 的三个查询结果与首版逐字节一致。另在禁用 GPU 的进程中，用完整 Habitat-GS 的 Python 绑定复查已保存的 scene64 和 TUM NavMesh，逐项核对 3 条官方样例与 44 条自建开发路径的吸附点、可达性、路径距离和折线均一致。命令与退出 0 记录在 `logs/cpu_full_path_api.log`，PID 1999558。

## 2026-12-23 补充自建场景及同机位观测

| 场景开发集 | D 原端点有路 / 固定直段可走 | D 候选共用扫掠，基本足迹 | D 候选共用扫掠，含限距余量 |
| --- | --- | --- | --- |
| Freiburg1，44 条 | 9 / 9 | 7 PASS、2 UNKNOWN | 4 PASS、3 BLOCKED、2 UNKNOWN |
| Freiburg3 long office household，44 条 | 16 / 12 | 12 PASS、2 BLOCKED、2 UNKNOWN | 9 PASS、6 BLOCKED、1 UNKNOWN |
| ICL-NUIM，44 条 | 6 / 5 | 6 PASS | 6 BLOCKED |

Freiburg3 的 124,552 面生成 18.1375 m²、2 岛，场景适配 0.347 s、烘焙 0.06665 s。重开输出与本轮第一次逐字节一致。共用扫掠在 `physical/run_001/fr3_dev_d`。代表例 `s4-04` 的 D 路长 0.396037 m、共同检查的最近距离 0.070711 m。 `s4-13` 的 D 直走约 0.400000 m，最近距离 0.087888 m，基本足迹均因碰撞受阻。两条移除桥接后仍受阻。这一场景没有独立场景真值，属于规划与同输入碰撞检查分歧。

ICL 的 A 碰撞层 10,907 面生成 1.5878 m²、2 岛，场景适配 0.113 s、烘焙 0.00774 s。D 只读 `icl/run_001/A/scene/measured_collision.usdc` 和冻结 `queries/paths.json`。独立参考由共用检查器保管并执行。两边同出路线的四例中，`s2-08` 的 A 路径 0.500000 m，D 0.432994 m，D 含原端点桥接的 XY 路程为 0.436348 m，其他 3 例均约 0.400 m。原始路径比较在 `physical/run_001/icl_dev_d`。

这一开发里程碑保存了改进前证据。当时建议以现有基本足迹静态扫掠作为 D 路线的放行条件，保持原查询、碰撞体、烘焙参数和净距余量。后续已同期锁定方案并完成两次独立的开发与确认复测。Freiburg3 两条受阻路径另有从原始三角面追到 Recast 和 Detour 的事后诊断。 [准入双遍复测](../physical/admission_replay.md) [Freiburg3 低障碍诊断](diagnostic.md)

Freiburg1 同机位观测读取 `fr1/run_002` 的 1,497,745 个完整 SH3 高斯与 `fr1/run_001` 的原碰撞体和 t0412/t0440 相机。两条运行的米制调查文件 SHA 完全一样。将高斯位置、各向异性旋转、SH 各带和相机转换至 Habitat Y-up。官方模拟器实际读取 `.gs.ply`、`fr1_collision.ply` 和 `fr1.navmesh`。输出 640×480 三帧，两个实际机位的有限正深度覆盖分别是 303,906/307,200 和 304,009/307,200。复位 RGB 完全一致，深度在容差内全部一致。进程采样峰值 1,268 MiB，启动空闲 4,425 MiB。初始化 7.072 s，三次同步传感器 API 调用 7.75/3.47/3.52 ms，端到端命令 8.954 s。 `tum_package/{receipt,same_world,cameras}.json`、`tum_rgbd/report.json`、`logs/tum_rgbd.log` 及 `logs/tum_rgbd.gpu.csv` 可回查。观测进程是离线同轨迹回放，通行与轮驱外部验证仍独立。三帧采样不提供稳定性能分位数。

本实验按个人研究范围使用 Habitat-GS。发布样例数据卡标 Apache-2.0，TUM 原始论文记有早期许可说明，本轮以 [TUM 当前数据页](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) 的 CC BY 4.0 为准，ICL 官方项目数据页标 CC BY 3.0。轻量逐路径输出来自实验。拼接图、完整高斯、独立真值数据、官方源码、二进制和本地补丁均保留在服务器。图在 `habitat/run_001/local_review/`，与各模型的状态记录同行。 [Habitat-GS 根许可](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/LICENSE) [样例数据卡](https://huggingface.co/datasets/RukawaY/gs_scenes/blob/9ea47e0f108f4d57db1087ab1468f320e729e72f/README.md) [TUM 数据集论文](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf#page=1) [ICL 官方数据许可](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html)

ICL 独立 OBJ 上 44 条原始直段为 14 PASS、30 BLOCKED，D 直段误放 0/30、未放行 9/14。D 的 6 条带原端点的候选在 USD 与独立 OBJ 检查中均通过基本足迹，含附加净距均阻挡。以 `s2-08` 为例，原直段在 USD 与 OBJ 均阻挡，D 绕行经添加端点桥接后通过独立参考。该比例的分母只属于 ICL 固定短段。 [ICL 评测文档](../physical/README.md)
