# Fly2Twin 第二阶段：深度实验、三机并行与仿真闭环

## Codex 实际执行 Prompt · Phase II

> **这是执行任务书，不是重新写计划的任务。**\
> 目标：在第一轮真实成果上继续定位算法问题、扩大关键受控实验、完成三服务器并行，并将重建推进到有度量依据的仿真资产。\
> 用户每天可投入约 3--5 小时，用于学习、讨论、决策和结果审核。\
> 研究基线：`research/one-week-sprint-2026-12-01`，HEAD
> `5e15bd174be190fca433ca10e472faf314441cd3`。\
> 原始周报分支：`weekly/2026-11-29`，基线
> `69a38c381083ea61867e6cf852be31ff2521485a`。

------------------------------------------------------------------------

# 0. 最高优先级：这次必须真正做实验

第一轮已在同一天内完成多个阶段，形成了大量报告和脚本；但"七个阶段都有日结"不等于用户已经掌握
Pipeline，也不等于已经完成系统性研究。

**本轮禁止把主要精力再次用于写计划、写总结、生成架构图或创建空实验脚本。**

执行规则：

1.  先复用第一轮真实成果，再开展新增实验。
2.  只有真实执行、产生原始日志和产物、独立复核通过，才可标记
    `completed`。
3.  写了代码、生成配置、dry-run、CPU 合成测试，不得冒充真实数据实验。
4.  不把第一轮 40 图/500 步筛查当成完整 220 图/15k 正式结论。
5.  不把静态射线查询通过写成导航通过。
6.  不把本机调度通过写成三服务器并行通过。
7.  不把教学文档写完写成用户掌握；必须等用户本人完成复述。
8.  不为赶时间缩小实验、跳过对照或把阶段合并成文字说明。
9.  也不为制造工作量而做无意义实验。每项新增计算必须回答明确研究问题。
10.  不伪造时间跨度。所有阶段使用真实时间戳；若同一天完成，就如实记录，不把"第
     3--7 天"写成已过去五天。

**核心原则：我们要的是研究进展，不是研究进展的文档外观。**

## 0.1 保护现有成果

-   从 `5e15bd1` 创建新分支/工作树，例如
    `research/phase2-deep-validation-2026-12-01`。
-   不修改 `weekly/2026-11-29`、`main` 或第一轮研究分支。
-   不覆盖第一轮实验目录、历史模型、数据、权重和报告。
-   不运行 `git reset --hard`、`git clean -fdx`、批量 kill
    或删除未知文件。
-   新实验使用唯一运行名和独立输出目录。
-   默认行为变化必须先通过回归审计，不得静默修改生产结果。

------------------------------------------------------------------------

# 1. 第一轮成果与尚未完成的问题

先读：

-   [`final_report.md`](https://github.com/780308/fly2twin/blob/research/one-week-sprint-2026-12-01/study/sprints/2026-12-01/final_report.md)
-   [`daily_log.md`](https://github.com/780308/fly2twin/blob/research/one-week-sprint-2026-12-01/study/sprints/2026-12-01/daily_log.md)
-   [`independent_review_days3_7.md`](https://github.com/780308/fly2twin/blob/research/one-week-sprint-2026-12-01/study/sprints/2026-12-01/independent_review_days3_7.md)
-   [`next_steps.md`](https://github.com/780308/fly2twin/blob/research/one-week-sprint-2026-12-01/study/sprints/2026-12-01/next_steps.md)

## 1.1 已有成果：不要重复

### Offline Pipeline

Truck：251 张图，251/251 相机注册；220 训练、31 开发；D 使用增量式
COLMAP、公开 VGGT-1B、Fly2Twin 融合和 gsplat 15k 训练；最终 1,117,101 个
SH3 Gaussian。固定视角 PSNR 19.77 dB、SSIM 0.7604、LPIPS
0.1799。已有独立 PLY 重开、网页漫游、Mesh 导出和 Isaac 静态碰撞查询。

### 相机前端

A/B/D：

  路线                             PSNR 现象

-------------------------- ---------- ----------------------------

  A：公开相机 + VGGT-1B        18.43 dB 参考
  B：GLOMAP + VGGT-1B          15.87 dB 三条相邻边 149°--169° 跳变
  D：增量 COLMAP + VGGT-1B     19.77 dB 跳变消失

三条边 69→70、109→110、226→227 的冻结库内点数为 627、645、710。GLOMAP
最终模型中两端进入同一 3D landmark 的匹配数为 1、0、0；增量式 COLMAP 为
455、441、489。追加 BA 后全局解的跳变仍存在。**尚未精确定位 GLOMAP
的首个故障阶段。**

### 深度与尺度

-   D 共同网格支持率：VGGT-1B 93.67%，DA3 91.78%，分母 1,850,061。
-   历史完整 220 图、15k 结果：VGGT-1B 19.77 dB，DA3 16.62 dB。
-   D40 比较过 16/12/4 与 16/8/8。
-   40/30/10 只完成第一个 40 图窗口，**没有完成完整 220 图**。
-   D220 revisit on/off：同一批点到面对应残差下降，5 mm F-score 约从
    2.61% 到 3.34%，点云从 225,802 降到 196,965。
-   D40 revisit 的结果不同，短片段中几何分数和覆盖下降。

### Fusion / Gaussian

-   D40：40 训练图、5 开发图。
-   9 组融合筛查、11 组 × 500 步 Gaussian 短训。
-   只有一个随机种子。
-   关闭深度损失：PSNR 增加约 0.48 dB，但激光投影深度 5 cm 命中率下降约
    5.07 个百分点。
-   支持数提高到 3：几何命中有所提高，PSNR 下降约 0.25 dB。
-   关闭 densification/pruning 后 PSNR 更高，但纹理、SSIM、LPIPS
    和深度命中变差。
-   **尚未在完整 220/31、15k、多随机种子上验证这些筛查结论。**

### Mesh / Isaac

-   已完成 8 份 Mesh 候选的拓扑、射线和激光评价。
-   120k 面与 60k 面在 298,220 条射线上分别命中 209,128、209,115 条。
-   5 mm F-score 约 21.32%、21.42%。
-   60k 面已导入 Isaac Sim 5.0.0；CPU PhysX 与 Open3D 对 20 条射线一致。
-   **这是静态碰撞查询，不是自由空间验证或导航验证。**
-   Truck 的真实地面、重力和自由空间尚未独立确认。

### 三服务器

-   RTX PRO 6000：本机任务调度、GPU 探针、后台任务和结果回收通过。
-   RTX 4090、RTX 5090：连接 Bastion/节点 TCP 22 超时，远程任务回收均为
    0。
-   `scheduler.py` / `node_runner.py` 已有 SSH/rsync
    实现，但只在本机闭环验证。
-   不能把"写了 SSH 调度器"说成"远程集群可用"。

### 外部阻塞与学习

-   VGGT-Omega 权重仍为 HTTP 401 / GatedRepo，不得绕过授权。
-   Truck 原始 MP4 仍受 Google Drive quota exceeded 阻塞；C-stills
    已完成，但不等于原始视频链路完成。
-   用户 teach-back 题目已写出，但用户尚未实际作答。

------------------------------------------------------------------------

# 2. M0：代码兼容与数据身份审计

第一轮为了实验加入参数入口，修改了：

-   `recon_core/fusion.py`
-   `recon_core/revisit.py`
-   `recon/gaussian/train.py`
-   `recon/gaussian/strategy.py`
-   `scripts/truck/depth_fuse.py`
-   `scripts/truck/appearance.py`

必须：

1.  比较 `69a38c3` 与 `5e15bd1` 的源码差异。
2.  核查 confidence quantile、min support、support log-ratio、base
    voxel、revisit diagnostics、densification/pruning、depth loss
    等新参数的默认值。
3.  确认默认路径没有被静默改变。
4.  重跑共享核心和通用测试。
5.  在隔离目录中用第一轮 D 输入和原配置重放默认融合。
6.  对比历史深度缓存、融合点云、训练身份、PLY 和指标。

验收：默认行为与历史 D 兼容；所有差异有解释；输出
`M0_compatibility_audit.md` 和哈希对照。不得为了通过测试改写历史实验。

------------------------------------------------------------------------

# 3. M1：真正打通三服务器并行

这是 P0，不允许再次停留在本机调度。

## 3.1 已知 SSH 配置

用户 Windows 端配置：

``` sshconfig
Host bastion
    HostName 100.66.1.8
    User seriessync
    Port 22
    ServerAliveInterval 15
    ServerAliveCountMax 6
    TCPKeepAlive yes

Host gpu4090
    HostName 10.25.64.22
    User dongxianghong
    ProxyJump bastion

Host gpu5090
    HostName 10.25.64.20
    User dongxianghong
    ProxyJump bastion
    ServerAliveInterval 15
    ServerAliveCountMax 6
    TCPKeepAlive yes

Host gpu6000
    HostName 192.168.8.213
    User dongxianghong
    ProxyJump bastion
    ServerAliveInterval 15
    ServerAliveCountMax 6
    TCPKeepAlive yes
    Compression yes
```

另有 `4090-proxy`、`5090-proxy`、`6000-proxy`，它们带
`RemoteForward 127.0.0.1:17899 127.0.0.1:7899`。代理转发不等于服务器 SSH
互通。

## 3.2 网络诊断

从 RTX PRO 6000 检查：

-   Bastion TCP 22；
-   4090、5090 直连 TCP 22；
-   经 ProxyJump 的 SSH；
-   `ssh -G` 解析；
-   BatchMode 登录；
-   rsync 小文件上传/回收；
-   断线重连、退出码和哈希校验；
-   `~/.ssh/config`、known_hosts、SSH Agent、权限和路由。

不要只根据 IP 推断网络可达。

## 3.3 6000 无法访问 Bastion 时的恢复路径

不要无限重试同一个 TCP timeout。

1.  检查 6000 是否有其他授权网络出口或内网路由。
2.  检查用户 Windows/WSL 是否能分别连接 Bastion、4090、5090、6000。
3.  如果 Codex 不能直接访问 Windows/WSL，生成最小 PowerShell
    探针脚本，采集 `Test-NetConnection`、`ssh -G`、BatchMode SSH
    结果和退出码；不得输出私钥、Token。
4.  只在确实需要用户操作时，给用户一个准确命令运行一次。
5.  如果 Windows 可达三台服务器而 6000 不可达，研究安全的 Windows/WSL
    中转或 SSH reverse-forward；端口只绑定 `127.0.0.1`，不暴露公网。
6.  优先使用专用编排密钥或用户现有 SSH Agent；不得复制用户 Windows
    私钥到服务器。
7.  添加 `authorized_keys`、建立新身份或修改 Bastion
    配置前，说明最小变更和影响。
8.  如果网络策略确实阻断，保留证据和恢复条件，不能把阻塞标成完成。

## 3.4 复用现有调度器

优先审查和扩展：

-   `study/sprints/2026-12-01/cluster_setup/scheduler.py`
-   `study/sprints/2026-12-01/cluster_setup/node_runner.py`

不要重写一套重复系统。

每台远端完成：

1.  hostname、id、date；
2.  GPU 型号/UUID/驱动/CUDA；
3.  磁盘、内存、CPU；
4.  Python、PyTorch、gsplat、fused-ssim、pycolmap、Open3D；
5.  数据与权重 SHA；
6.  CUDA 张量、gsplat 前向/反向；
7.  rsync 传输和回收；
8.  SSH 断开后任务继续；
9.  退出码和产物 SHA 校验。

首轮每台远端只分配一张实测空闲 GPU；不要假设 8 张都空闲。每张 GPU
保留至少 20% 显存余量。

## 3.5 真实跨节点验收

至少完成：

-   4090：一项真实模型推理或训练；
-   5090：另一项独立真实实验；
-   6000：主控、集成和评价。

每个任务使用相同完整代码 SHA、明确数据/权重身份、独立 task
ID，必须远程实际执行并由主控回收 SHA 校验。**远程 CPU echo 或 dry-run
不算完成。**

如果仍被网络阻断，继续单机实验，但 M1 必须保持
`blocked`，并说明用户端最小恢复动作。

------------------------------------------------------------------------

# 4. M2：定位 GLOMAP 三处异常边的首个故障阶段

这是最重要的算法诊断任务之一。

## 4.1 必须追踪的内部流程

锁定当前实际 GLOMAP/pycolmap 版本、源码
commit、编译选项和命令参数。按真实源码追踪：

1.  Two-view geometry / pair graph；
2.  View graph filtering；
3.  Rotation averaging；
4.  Global positioning；
5.  Track construction / merging；
6.  Triangulation；
7.  Bundle adjustment；
8.  Model filtering / export。

阶段名称以真实上游实现为准。

## 4.2 三条异常边逐阶段追踪

对 69→70、109→110、226→227，以及至少五条正常控制边，保存：

-   原始 keypoint index；
-   match index；
-   verified inlier；
-   two-view geometry 类型和可用相对位姿；
-   是否进入 view graph；
-   rotation averaging 前后相对旋转；
-   global positioning 的相机中心关系；
-   Track ID；
-   三角化 3D point ID；
-   BA 前后关联变化；
-   最终是否保留；
-   对应原图和局部轨迹图。

如果现有 GLOMAP 日志不包含这些信息：

-   获取精确上游源码；
-   在隔离研究副本中增加 instrumentation；
-   不改生产路径；
-   以相同输入重跑；
-   保存每个阶段可独立读取的快照。

**验收：能回答这三条边的正确跨视图约束第一次在哪一步消失或被错误合并。**
只再次展示最终轨迹和 PSNR 不算完成。

## 4.3 修正干预

定位首个故障点后，最多设计三项小型干预：

-   异常边几何约束的稳健过滤/加权；
-   rotation averaging 或 view graph 参数的单变量对照；
-   Track 构建或三角化阈值的单变量对照。

固定图像和匹配库，保留对照组。记录注册率、异常边、旋转、中心轨迹、Track、重投影。再用冻结
D 深度做多视图支持敏感性验证。只有候选改善相机质量才进入后端 Gaussian。

不得仅手工加约束三条边后就声称算法改进；必须检查正常边和全局模型。

输出：`M2_glomap_failure_localization.md`、逐阶段
CSV/JSON、轨迹图和最小复现命令。

------------------------------------------------------------------------

# 5. M3：完整 220 图窗口、尺度和 Revisit 对照

第一轮 D40 窗口实验不够。现在必须完成完整 220 图。

## 5.1 固定条件

-   D 的 251 张照片和增量相机；
-   220 训练图、31 开发图；
-   VGGT-1B 固定源码和权重 SHA；
-   所有组统一输出网格 **392×224**；
-   相机 K 按相同半像素规则缩放；
-   同一工作坐标、评价掩码和激光参考；
-   开发图不得进入深度预测。

## 5.2 完整窗口排程

------------------------------------------------------------------------------------------

  ID               设置                  220 图预计窗口数 问题

---------------- ---------------- --------------------- ----------------------------------

  W1               首窗 16 / 新增                      18 当前 Truck 基线
                   12 / 重叠 4                            

  W2               首窗 16 / 新增 8                 约 26 更多重叠是否提高尺度一致性
                   / 重叠 8                               

  W3               首窗 40 / 新增                       7 更大上下文是否减少窗口数量和漂移

                   30 / 重叠 10                           
  ------------------------------------------------------------------------------------------

如果某窗口受模型输入限制或显存影响，先检查真实限制、分块和
offload；不能偷偷降低某组分辨率后继续称公平比较。

## 5.3 每组记录

-   窗口成员帧 ID；
-   重复前向图像数、唯一图像数；
-   窗口数；
-   每窗推理时间；
-   峰值 allocated/reserved 和设备级显存；
-   每窗尺度；
-   每条重叠边深度比例和残差；
-   轨迹残差；
-   未锚定连通分量；
-   深度有效像素；
-   多视图支持率；
-   融合点数和体素；
-   点云覆盖；
-   固定激光双向几何误差。

## 5.4 尺度与 Revisit 消融

固定同一窗口预测，比较：

1.  trajectory prior only；
2.  trajectory + adjacent shared-frame constraints；
3.  trajectory + shared-frame + revisit。

如果实现和数学条件允许，可增加
shared-only；必须说明无绝对锚的连通分量仍有尺度自由度。

Revisit 必须同时报告：

-   每轮候选数；
-   固定对应数量；
-   同一批对应修正前后残差；
-   每轮新匹配集合残差；
-   `exp(delta)-1` 逐帧修正量；
-   修正量与相机位置/轨迹残差的关系；
-   点云覆盖；
-   双向激光 F-score；
-   失败和未改善区域。

不能只用每轮不断变化的匹配集合声称"残差下降"。

## 5.5 下游验收

从每种排程选择代表候选，完成融合点云、固定视角投影、激光几何、漫游和同一评价脚本。若收益不足以抵消推理/显存/重复计算成本，保留原基线。

输出：`M3_window_scale_revisit.md`、逐窗
CSV、尺度图、融合几何对照和资源报告。

------------------------------------------------------------------------

# 6. M4：完整 220 图、15k、多随机种子 Gaussian 正式验证

第一轮 11 组 × 500 步、40/5、单 seed 只用于筛查。

## 6.1 正式矩阵

先完成
M3，选定稳定的深度/窗口基线。固定相机、训练/开发图、RGB、深度、评价掩码、训练分辨率和
schedule。

  配置                   深度损失   融合支持 其他

-------------------- ---------- ---------- -------------------------------------

  G0：基线                    0.1          2 原生产 densification、aniso、初始化
  G1：无深度项                  0          2 唯一训练变量为 depth lambda
  G2：更严格几何支持          0.1          3 唯一上游变量为 min support

G1 必须使用与 G0 完全相同的融合点云和初始 Gaussian
种子，隔离深度损失的作用。

G2 允许融合点云不同，但固定训练步数、初始点预算、采样 seed
和训练配置；明确说明它改变了初始化几何。

## 6.2 正式训练要求

-   每个配置至少 2 个 seed（例如 42、43）；
-   220 张训练图、31 张开发图；
-   正式 15,000 次更新；
-   使用真实生产 schedule；
-   保存 2k、4k、15k 检查点；
-   记录每张训练图访问次数；
-   记录 Gaussian 数量、复制/分裂/剪枝、opacity reset；
-   每 250 步记录 wall time、loss、显存和高斯数；
-   每个模型独立重开，渲染完整 31 张开发图。

资源不足时可先完成每配置一个 seed，再决定是否补第二 seed；但不得把单
seed 筛查写成稳健结论。

## 6.3 多目标评价

外观：PSNR、SSIM、LPIPS、均值/中位数/P10/P90、逐视图、最差 5
帧、漫游连续性。

几何：Gaussian 渲染深度与激光投影深度、5/10 cm
命中率、融合点云双向距离、5/10/20 mm F-score、点云覆盖和密度。

成本：训练时间、峰值显存、最终 Gaussian 数量、导出大小、重载时间。

按 Pareto 分析，不按单一 PSNR 选冠军。只有两个 seed
方向一致且没有严重最差视角退化，才推荐扩大正式训练。

输出：`M4_fullscale_gaussian_validation.md`、逐帧
CSV、训练曲线、重开报告和 Pareto 图。

------------------------------------------------------------------------

# 7. M5：Mesh 评价收敛与几何置信度

第一轮 60k 与 120k Mesh 的 F-score 只差约 0.1 个百分点，且只用 2M
面积采样点。

固定 D→scan Sim(3)、官方裁剪、激光参考和距离阈值，不重新 ICP。

对 60k、120k Mesh 至少比较：

-   250k；
-   500k；
-   1M；
-   2M；
-   4M 面积采样点。

每个预算至少 3 个随机 seed。额外用顶点采样作反例，不把它作为主评分。

统计：

-   Precision/Recall/F-score；
-   双向 P50/P90；
-   5/10/20 mm；
-   采样方差；
-   bootstrap 置信区间；
-   计算耗时和内存。

如可行，按车辆、地面、背景、稀疏边界等区域分层；若没有可靠语义，使用空间分块，不凭肉眼标注语义精度。

验收：说明 60k/120k 排名是否随预算和 seed 改变，给出数值不确定性。输出
`M5_mesh_metric_convergence.md` 和收敛曲线。

------------------------------------------------------------------------

# 8. M6：真正适合导航/仿真的米制场景

Truck 适合静态表面和碰撞射线，不适合直接得出导航能力结论。

## 8.1 真实数据盘点

优先检查：

-   `fly2twin_work/data/data_inventory.json`；
-   同级 `s20_work/`；
-   现有办公室 RGB/深度/点云/FAST-LIO/LiDAR/IMU；
-   `office_gs_04`、`office_gs_03` 等历史录制；
-   ROS bag、相机内参、LiDAR 外参、时间同步和参考地图。

如果完整 office_gs_04
数据存在，优先选它作为导航资产场景。不要假设文件一定存在。

## 8.2 场景标准

尽量具备连贯
RGB、可靠位姿、米制参考、LiDAR/深度、可确认地面、室内结构、连通空间和机器人尺寸。

如果没有现成场景满足要求，列出缺失项和最小补采集方案；不要用 Truck
任意工作单位伪装成米制导航环境。

## 8.3 重建与自由空间

若 office 数据可用：

1.  核对 ROS bag、相机帧、LIO 轨迹和传感器外参；
2.  建立米制参考；
3.  检查 RGB 时间戳与 pose 插值；
4.  使用 Fly2Twin external pose / BA；
5.  运行可用深度模型；
6.  完成窗口尺度、回访、多视图融合；
7.  训练 Gaussian；
8.  导出 TSDF/Mesh；
9.  对齐米制、地面和重力；
10.  保存每一步坐标变换。

先选约 300--800 个关键帧的连续、结构完整子场景，不要一上来处理 3,470
帧全量。

建立三态空间：

-   `occupied`：有真实表面证据；
-   `free`：有效传感器射线从传感器原点到首次命中表面之间确认；
-   `unknown`：未观测、被遮挡或传感器不覆盖。

优先用 LiDAR 射线和真实位姿；若只有
RGB-D，使用相机射线和深度置信度。不能把视锥外或深度无效区域默认成 free。

输出 3D/2D occupancy、free/occupied/unknown
可视化、地面高度、重力方向、坐标系、单位和机器人 footprint inflation。

## 8.4 Isaac Sim 最小路径验证

-   导入 Gaussian visual asset 和 collision mesh；
-   检查两者偏移；
-   添加可信地面和重力；
-   加载现有机器人资产；若没有，建立尺寸明确的简化 footprint；
-   从占据图采样 start/goal；
-   运行规划器；
-   用 PhysX 做路径上的碰撞查询；
-   至少测试 10 条不同难度路径，包括窄通道、绕障碍和 unknown 边界。

如果只做静态几何查询或 A\*，必须准确标注，不得称为完整机器人运动控制。

`recon sim` 的 DiffDrone 飞行评估与 Isaac Sim/PhysX
不同，不能混称。只有尺度、地面、重力和自由空间通过验证才运行导航任务。

输出：`M6_metric_navigation_scene.md`、USD、occupancy
图、路径和碰撞记录。

------------------------------------------------------------------------

# 9. M7：原始视频到最终资产的真实全链路

第一轮 C-stills 只验证官网 251
张采样图，没有从原始视频解码开始的完整链路。

## 9.1 数据选择

优先级：

1.  Tanks and Temples Truck 原始 MP4 若可完整下载且 MD5
    校验通过，继续使用；
2.  否则可使用作者公开的连续原始视频，例如 SkySplat Windsor silo：
    -   <https://skysplat.net/DJI_20250731122012_0009_D_windsor_silo_new_small.mp4>
    -   <https://skysplat.org/docs/skysplat-blender-walkthrough/>
3.  也可选择其他允许下载、没有剪辑切换、相机运动连续的真实采集视频。

不得把教程成片、最终渲染视频或拼接视频冒充原始采集视频。

## 9.2 必须从 MP4 开始

完整执行：

1.  下载、文件大小和 SHA-256；
2.  ffprobe codec、分辨率、帧率、时间基和时长；
3.  完整解码；
4.  保存原始 PTS；
5.  低分辨率清晰度扫描；
6.  均匀时间分箱选帧；
7.  frame manifest；
8.  相机估计；
9.  深度；
10.  窗口尺度；
11.  融合；
12.  Gaussian 训练；
13.  固定视角评价；
14.  漫游；
15.  点云/Mesh/碰撞导出；
16.  独立重载。

Omega 不可用时使用公开 VGGT-1B 或 DA3，但必须记录与上游默认 Omega
的差异。

解释为什么 uniform time bins 不等于空间覆盖、sharpness 不能替代视差、PTS
不能简单等于
`frame_index/fps`，并追踪视频帧如何进入相机、深度、融合和最终资产。

若素材没有几何真值，只做外观与自一致性评价，不声称米制几何精度。

输出：`M7_raw_video_full_pipeline.md`、视频身份、帧表、相机、深度、点云、Gaussian、Mesh、视频和展示。

------------------------------------------------------------------------

# 10. M8：机载 ROS / Offline Pipeline 的边界与集成

本轮至少把在线和离线两条路径的接口真正理解清楚。

阅读：

-   `ROS_Compatibility_layer/README.md`
-   `ROS_Compatibility_layer/docs/ARCHITECTURE.md`
-   `ROS_Compatibility_layer/docs/G4_BASELINE_SPEC.md`
-   `ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/ONBOARD_V1.md`
-   `ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/G4_INTEGRATION.md`
-   `ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/CAMERA_EXTRINSIC.md`
-   `ROS_Compatibility_layer/src/drone3d_reconstruction_core/docs/NX_BRINGUP.md`
-   `recon_core/README.md`

实际检查 ROS Noetic 环境。若可用，构建 catkin workspace 并执行 CPU
测试；若不可用，检查已有 Docker 镜像或隔离容器，不修改宿主系统。

对一段短 bag 或 recording 验证消息时间戳、pose 插值和窗口组装。Omega
权重不可用时，不得伪装原生在线推理完成；可以用缓存或测试后端验证接口，但必须标记替代。

比较机载 40/5、离线 40/30/10 和 Truck 16/12/4 的差异。此阶段优先级低于
M2--M7，不得因 ROS 环境缺失阻塞离线主线。

输出：`M8_online_offline_architecture.md`、构建/测试日志和阻塞清单。

------------------------------------------------------------------------

# 11. 三服务器资源分配

---------------------------------------------------------------------------

  节点                                默认职责

----------------------------------- ---------------------------------------

  RTX PRO 6000 Blackwell              主控、实验登记、关键验证、数据集和
                                      Isaac 集成

  8×RTX 4090                          深度窗口推理、相机/融合对照、Gaussian
                                      训练

  8×RTX 5090                          独立窗口/模型/训练对照、重复 seed

                                      和评价
  ---------------------------------------------------------------------------

不做跨节点 DDP/NCCL；本轮只做独立实验并行。不同节点固定相同完整代码
SHA，每个实验独立输出目录，结果统一回收。根据实时
GPU/内存/磁盘状态分配任务，不默认占满 16 张远端 GPU。

推荐并行：

-   6000：主控、数据/评价、关键主实验；
-   4090：某个窗口排程深度推理或 Gaussian 配置；
-   5090：另一窗口排程或不同 seed；
-   CPU 密集 GLOMAP、几何评价和网格采样按各节点负载安排。

------------------------------------------------------------------------

# 12. 实验登记与变量控制

每项实验必须登记：

``` json
{
  "experiment_id": "P2-M4-G1-seed42",
  "question": "本实验回答的单一问题",
  "hypothesis": "可被实验推翻的假设",
  "git_sha": "full commit SHA",
  "dataset_manifest_sha256": "...",
  "image_sha256_manifest": "...",
  "camera_sha256": "...",
  "depth_model": "...",
  "weights_sha256": "...",
  "window_config": "...",
  "fusion_config_sha256": "...",
  "training_config_sha256": "...",
  "seed": 42,
  "node": "gpu4090",
  "gpu_uuid": "...",
  "changed_variables": ["..."],
  "fixed_variables": ["..."],
  "status": "planned/running/completed/failed/blocked",
  "stdout": "...",
  "stderr": "...",
  "exit_code": 0,
  "artifacts_sha256": "..."
}
```

必须固定或报告：

-   RGB 文件 SHA、frame ID/PTS；
-   训练/开发划分；
-   相机 K、c2w、畸变、图像网格；
-   深度模型、权重、预处理、网格；
-   工作尺度和训练归一化；
-   窗口成员和重叠；
-   融合邻居、支持、置信度、体素；
-   初始 Gaussian 数量和 seed；
-   训练步数、schedule、每帧访问次数、loss；
-   渲染分辨率、掩码和评价实现；
-   激光配准、裁剪、采样预算和随机种子。

多个变量一起变化必须标记为组合实验，不得作单因素因果结论。

Truck 的 31 张开发 RGB 参与了 SfM，因此只能称为固定相机 RGB
holdout，不是完全独立相机测试。开发图不得进入深度预测、融合先验或外观训练。

------------------------------------------------------------------------

# 13. 用户学习与每日交互

用户每天可投入约 3--5
小时。把用户时间用于理解、决策和审核，不要让用户阅读大量日志。

每个模块教学至少包括：

-   直觉解释；
-   核心数学；
-   代码调用链；
-   输入输出；
-   真实实验图；
-   参数和失败模式；
-   3 道以内的理解检查题。

每天向用户提出 1--3
个与当天真实实验直接相关的问题。用户回答后指出正确、混淆和缺失部分，用当天真实帧/公式/图解释，再让用户重新表述。没有用户实际回答时标记
`pending`。

每日简报固定为：

``` text
今日实际完成：
最重要的实验结果：
失败或阻塞：
需要用户决策：
下一步：
```

不要用冗长进度描述替代实验数据。

------------------------------------------------------------------------

# 14. 新阶段交付目录

在新分支创建：

``` text
study/phase2/2026-12-01/
├── PHASE2_EXECUTION_LOG.md
├── experiment_registry.csv
├── M0_compatibility_audit.md
├── M1_cluster/
├── M2_glomap/
│   ├── failure_localization.md
│   ├── stage_snapshots/
│   ├── edge_trace.csv
│   └── interventions/
├── M3_depth_scale/
│   ├── window_comparison.md
│   ├── window_manifest/
│   ├── scale_residuals.csv
│   └── geometry_comparison/
├── M4_gaussian/
│   ├── experiment_matrix.csv
│   ├── runs/
│   ├── paired_metrics.csv
│   └── pareto_analysis.md
├── M5_mesh/
│   ├── sampling_convergence.md
│   └── confidence_intervals/
├── M6_navigation/
│   ├── scene_selection.md
│   ├── metric_scene.md
│   ├── occupancy/
│   ├── isaac/
│   └── path_tests/
├── M7_raw_video/
│   ├── source_manifest.json
│   ├── frame_manifest.csv
│   ├── camera/
│   ├── depth/
│   ├── fusion/
│   └── final_assets/
├── M8_ros/
├── teaching/
├── observations/anomaly_ledger.md
├── final_report.md
└── artifacts.sha256
```

大模型、数据、完整 Gaussian PLY 和大缓存不要提交
Git。只提交轻量脚本、配置、图表、报告和哈希清单。

------------------------------------------------------------------------

# 15. 执行顺序与验收门

**Gate 0 --- 代码兼容：** 新分支建立；历史 D
默认路径回归通过；核心测试通过。

**Gate 1 --- 三服务器：** 4090、5090 完成真实远程 GPU
任务并回收；否则明确 blocked，不得声称并行完成。

**Gate 2 --- GLOMAP：**
三条异常边首个故障阶段已定位，或给出充分技术证据说明无法继续定位；至少一个单变量修正干预完成。

**Gate 3 --- 完整窗口/尺度：** 至少两种排程覆盖完整 220 图，尺度和
revisit 有全场对照。

**Gate 4 --- Gaussian：** 至少 G0/G1/G2、两个
seed、220/31、15k，所有模型独立重开并联合评价。

**Gate 5 --- Mesh：** 多采样预算、多 seed、置信区间和几何收敛结论完成。

**Gate 6 --- 仿真：** 至少一个真实度量场景有
free/occupied/unknown，Isaac 中完成视觉/碰撞和路径/碰撞验证。

**Gate 7 --- Raw video 与教学：**
原始视频到最终资产全链路完成；用户本人完成至少三个模块的 teach-back。

阶段可因实际资源或外部权限受阻，但必须保持 `blocked`，不能改写成完成。

------------------------------------------------------------------------

# 16. Codex 立即启动指令

不要先向用户提出一串偏好问题。按顺序开始：

1.  检查当前仓库、分支、HEAD、工作树和历史实验目录。
2.  从 `5e15bd174be190fca433ca10e472faf314441cd3`
    创建新的研究分支/工作树。
3.  读取第一轮 final report、daily log、independent review 和 next
    steps。
4.  创建本轮 experiment registry。
5.  执行 M0 兼容性审计。
6.  并行开始 M1 网络诊断与 M2 GLOMAP 源码追踪。
7.  M0 通过后，执行 M3 全量窗口/尺度实验。
8.  根据 M3 结果冻结 Gaussian 基线，再执行 M4。
9.  并行开展 M5 Mesh 收敛和 M6 度量场景盘点。
10.  执行 M7 原始视频全链路。
11.  最后补齐 M8 在线/离线架构验证与用户 teach-back。

如果 Codex 支持 subagents：

-   Agent A：GLOMAP C++ 阶段追踪；
-   Agent B：完整窗口/尺度实验；
-   Agent C：三机网络和调度；
-   Agent D：度量场景与仿真资产；
-   主代理：实验身份、资源调度、结果和决策。

多个代理不得同时修改同一文件或运行目录。

------------------------------------------------------------------------

# 17. 最终成功定义

本阶段只有在以下事实有证据时才能签收：

-   [ ] GLOMAP
    三条异常边的首个故障阶段已定位，或有充分证据说明为何无法定位；
-   [ ] 至少一个 GLOMAP 修正干预完成受控验证；
-   [ ] 完整 220 图窗口排程对照完成；
-   [ ] 尺度、共享边和 revisit 的边界经过全场实验验证；
-   [ ] Gaussian 至少三个配置、两个 seed、15k 正式训练；
-   [ ] 外观与几何指标联合分析；
-   [ ] Mesh 采样收敛和置信区间完成；
-   [ ] 至少一个度量场景完成 free/occupied/unknown；
-   [ ] Isaac Sim 完成视觉/碰撞和路径/碰撞验证；
-   [ ] 原始视频从解码到最终资产全链路完成；
-   [ ] 4090 和 5090
    完成真实远程任务和结果回收，或保留明确阻塞及用户端恢复脚本；
-   [ ] 用户本人完成至少三个模块 teach-back；
-   [ ] 所有结果可追溯到代码、配置、数据、权重、日志和产物 SHA；
-   [ ] 失败和负面结果完整保留。

**最终目标：不是把 Fly2Twin 仓库变得更大，而是让用户真正掌握一套可复现的
3D 重建
Pipeline，理解各模块的作用和局限，能够依据实验判断如何改进，并把重建结果转化为可信的仿真资产。**