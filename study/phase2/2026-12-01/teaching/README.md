# 用本轮数据理解 Fly2Twin

从 Truck 第 24 帧开始能同时检查深度、融合、激光和 RGB；从 S20 floor9 开始则可跟踪位置插值、激光首个回波、地图状态与路径查询。学习记录目前为 pending。请用实测帧号、分母和文件说明判断；本人作答后再登记反馈和复述。

| 模块 | 从输入沿哪条调用链走到输出 | 数学量、实测例子和容易失效的参数 | 自查 |
|---|---|---|---|
| M0 默认重放 | D 的 18 份窗口 → depth_fuse → recon_core.fusion → fused.ply | 同一帧的有效域和深度容差决定多视图支持，支持数默认 2；225,802 点的 PLY 哈希完全相同，报告耗时变化。 | 若报告文件 SHA 改变，哪些内容足以判断几何是否相同？ |
| M1 远端执行 | scheduler → SSH jump → node_runner → rsync → SHA 比对 | 2 台远端应分别返回真实 GPU 收据。目前 0/2。TCP 超时发生在认证之前，代理转发成功也不能证明 GPU 执行。 | 有了远端 CUDA 打印，还要用什么证明回收的是同一项训练？ |
| M2 相机 | 冻结匹配库 → 两视图旋转 → 旋转平均 → 10° 图过滤 → 建轨 → BA | 比较输入旋转和两相机解的相对旋转的夹角。三条目标边从树初始化到 L1 末失稳；按匹配数加权虽恢复三边，全局相邻跳变增加。 | 为什么三条局部边恢复还不足以把全局相机送进训练？ |
| M3 尺度和重访 | VGGT-1B 的深度、局部位姿 → 轨迹尺度和相邻共享帧对数比 → 帧尺度修正 → 点云 | 求解量为 log s；深度乘数为 exp(δ)。每轮冻结同一批点到面对应测前后残差，另用独立激光双向最近邻计分。查看第 24、248 帧对照和逐帧覆盖。 | 同一批对应的残差下降时，什么数据能发现整体覆盖反而恶化？ |
| M4 正式高斯 | RGB、c2w、固定融合初始化 → gsplat 渲染和生产 schedule → 完整 SH3 PLY → 固定 31 图重开 | G0/G1 对同一初始化改变深度损失系数；G2 的支持数改变几何种子。RGB 误差、结构相似性、感知距离与激光深度命中回答不同问题。 | 31 张开发图参与过 SfM，这一留出能在哪个环节检验泛化？ |
| M5 网格 | 固定 Sim(3) 和裁剪 → 三角面按面积采样 → 双向最近邻 → 空间块配对重采样 | F=2PR/(P+R)。高密度激光点到稀疏面积样本的最近邻距离随采样预算变化；4M 时 5 mm 的 120k−60k 差约 −0.033 个百分点，区间跨零。 | 为什么只取顶点会改变两种网格的排名？ |
| M6 米制空间 | 带时间戳的激光和位姿 → 首个回波射线 → 三态、足印膨胀 → A* → PhysX 扫掠 | 首次有效回波前提供 free 证据，回波提供 occupied 证据，射线未覆盖部分为 unknown。膨胀在米制地图中引入机器人尺寸。真实相机、点云和碰撞体之间还需外参及时间核验。 | 一条穿过 unknown 的无碰撞射线为什么还不能批准通行？ |
| M7 连续视频 | 容器 PTS → 全解码与清晰度 → 时间分箱 → 注册相机 → 深度、融合、训练与重开 | t=PTS×time_base。等时间段不保证相同路程，锐度高的纯旋转帧仍可缺少可三角化视差。输入是作者发布的 Windsor 航拍素材。 | 怎样从一张留出渲染追踪回 MP4 中的原始曝光帧？ |
| M8 机载接口 | 真实 RGB header、FAST-LIO /Odometry → 位姿插值 → FramePool、冻结窗口 → 后端接口 | 1,799 张 RGB 中有 1,791 张可插值。110 张真实帧在 40/5、40/30/10、16/12/4 下分别为 3、4、9 窗。不同设备的机体到相机外参须分别标定。 | 将 bag 写入时间当图像曝光时间会怎样影响窗内摆放？ |

**对照材料**　[M2 局部姿态](../M2_glomap/stage_snapshots/local_trajectories.png) · [M3 固定视角](../../../../../fly2twin_work/phase2_20261201/m3_w1_geometry_01/results/fixed-views.jpg) · [M5 收敛曲线](../M5_mesh/sampling_convergence.png) · [M6 三态](../../../../../fly2twin_work/phase2_20261201/m6_floor9_02/occupancy_retry/state_draft.png) · [M8 真实窗口](../M8_ros/recorded_windows.png)。

**不同场景的评价**　公开 Counter 历史运行使用原训练池 210 图中的 80 图和 30 张评价图，固定相机 PLY 重开均值 21.790 dB、SSIM 0.7537。S20 outdoor1 历史 coverage_on 以 80/8 单独评价，15.250 dB、SSIM 0.6302，米制与重力权威均为 UNKNOWN。本次重算了各自完整 PLY 的 SHA 和逐视图均值，两组均指向原独立产物。S20 floor9 CAL_DEV 的新里程计与激光结果另见 M6。 [逐场景证据](previous_scenes.json)

[默认重放的深度与融合投影](../../../../../fly2twin_work/phase2_20261201/m0_default_01/full_fusion/depth-fusion.png) · [M1 三个目标实际探测](remote_probe.png) · [M7 从视频选出的视角](../../../../../fly2twin_work/phase2_20261201/m7_video_01/showcase/source_views.jpg)

正式六臂各完成 15,000 次更新。seed42 的第 48 帧尤其适合检查平均与单图的差别：相机、初始化相同，关闭深度项后该帧从 22.82 降至 10.69 dB。 [G0 第 48 帧](../../../../../fly2twin_work/phase2_20261201/m4_production_d_01/G0-seed42/evaluation/ply/48-pair.jpg) · [G1 同机位](../../../../../fly2twin_work/phase2_20261201/m4_production_d_01/G1-seed42/evaluation/ply/48-pair.jpg) · [正式训练曲线](../../../../../fly2twin_work/phase2_20261201/m4_production_d_01/training-curves.png) · [TUM 办公室路径](../M6_navigation/figures/tum_occupancy_paths.png)
