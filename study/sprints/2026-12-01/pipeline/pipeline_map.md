# 从一张 Truck 照片到可重开的场景

读图时追踪两件事：相机决定一个像素往哪个方向看，深度决定沿这个方向走多远。两者共同决定融合点落在哪里。外观训练和碰撞建模从这里分叉，最后各有自己的验收。

```mermaid
flowchart TD
  RGB["251 张已去畸变的 Truck 照片"] --> CAM["全图 SfM · D 增量 COLMAP"]
  RGB --> SPLIT["冻结 220 训练 / 31 开发"]
  SPLIT -->|训练 RGB| DEP["VGGT-1B · 每窗 z / 置信度 / 局部相机"]
  CAM --> SCALE["轨迹锚 + 共享帧深度比 → 工作尺度"]
  DEP --> SCALE
  SCALE --> FUSE["反投影、邻图检查、体素聚合"]
  FUSE --> CLOUD["融合点云"]
  CLOUD --> GS["gsplat 训练与增密"]
  SPLIT -->|训练 RGB| GS
  CAM --> RENDER["固定开发相机渲染"]
  GS --> RENDER
  SPLIT -->|开发 RGB 只作外观评分| RENDER
  GS --> EXPORT["完整 SH PLY 与相机 → 浏览器 / 视频"]
  FUSE -->|受支持的训练深度| TSDF["TSDF → 三角网格 → 碰撞射线"]
  CLOUD --> GT["对齐激光扫描后评几何"]
  TSDF --> GT
```

## 源码与当场可查的输入输出

路径以研究工作树为根。通用入口是 `python -m recon.cli run --config <yaml> --through <stage>`，`recon.pipeline.run` 校验配置、显式输入及 recon/recon_core 的 Python 源码指纹。外部模型源码和依赖须单独登记。CLI 在各阶段写 `complete.json`。Truck 用通用 CLI 做输入接收，用下表的适配器完成深度、训练、评价和导出。续跑 Truck 要对照适配器的输入身份及逐窗哈希。[通用入口](../../../../recon/cli.py) · [阶段分派](../../../../recon/pipeline.py) · [Truck 正式运行入口](../../../../scripts/truck/run_arm.py)

| 阶段 | Truck 代码入口与主要对象 | 读入 → 写出 | 首先核查的参数、故障和测试 |
|---|---|---|---|
| prepare | `scripts/truck/input_prepare.py:prepare`、`recon.pipeline.prepare` | RGB 路径、有序 frame_id 和合成时间索引 → manifest、selection、帧身份表 | 分开查训练/开发 ID、图像字节、分辨率。Truck 静态图的索引不能用作实测视频 PTS。视频入口另见 `recon/video/extract_frames.py`。测试 `tests/test_pipeline_cpu.py`、`test_phone_stages.py`。 |
| pose | `scripts/truck/frontend.py:main` → `recon.video.sfm.main`；接收时 `pose.provider=external` | 匹配数据库 → 共享针孔稀疏模型 → `cameras.npz` 中 frame_ids、c2w[N,4,4]、K[N,3,3] 与稀疏点 | B 用全局求解，D 复用已验证匹配做增量求解。检查注册数、相邻光轴角和重投影 P50/P90。见 `tests/test_sfm_contract.py`、`test_ba_cpu.py`。 |
| depth | `scripts/truck/depth_inputs.py:Inputs.load` → `depth_vggt.py:infer/run_model` | 训练 ID、RGB、固定权重 → windows.json、每窗 prediction.npz 和 report.json；深度 [N,H,W,1]、置信度 [N,H,W]、w2c [N,3,4]、K [N,3,3] | 原版 VGGT-1B，518×294 整幅缩放，16/12/4 窗口。看输入哈希、真实输出形状和 `excluded_evaluation_frame_ids`。通用 Omega 入口读完整 manifest，训练子集到 fuse 才过滤。严格留出时应在推理前选帧。见 `tests/test_depth_plan.py`。 |
| 尺度与回访 | `depth_fuse.window_scales` → `recon_core.scale.trajectory_prior/solve_window_scales`；可选 `revisit.frame_log_scale_corrections` | 各窗局部相机、共同像素深度比、SfM 轨迹 → scale.json、scales.npz、工作坐标中的深度 | 查看每个连通分量是否有足够平移，观察共享帧数、尺度比残差。D 主结果有 18 窗、17 条相邻边，回访关闭。测试 `recon_core/tests/test_scale.py`、`test_revisit.py`。 |
| fuse | `scripts/truck/depth_fuse.py:fuse` → `confidence_mask/partners/supported_points/cloud_from_frames` | 有效域、已缩放的 z、K、c2w → good.npy、depth_m.npy（D 存工作单位）、initial.npz、带色 fused.ply、过滤图与逐帧计数 | 候选像素按步长 2；比较候选→多视支持→合并后的计数。每帧初选最多 6 个邻居，双向合并后可超过 6。边缘/弱纹理区域常被淘汰。测试 `recon_core/tests/test_fusion.py`、`test_revisit.py`。 |
| train | `scripts.truck.appearance.inputs` → `recon.gaussian.train.train` → `BaselineStrategy`、`schedule` | 融合初始点、图像、深度先验、归一化相机 → final.pt、curve.csv、train_visits.npz | 对齐随机种子、点预算、真实更新数、逐帧访问量。历史 D 的 2k、4k 是 15k 同排程的检查点；单独指定 2k 会改变增密日程。测试 `tests/test_gsplat_contract.py`。 |
| eval | `scripts.truck.appearance.evaluate` → `recon.gaussian.render.render`、`scripts.reproduction.fit_scene.score`；`saved_lpips.py` | 固定开发相机、SH 模型、目标 RGB → PNG、逐帧 CSV、均值/中位数、热图 | Truck D 在 640×357 全幅上按帧等权；SSIM 的有效中心扣掉四边各 5 像素。通用 `recon.evaluation.evaluate` 另有参照目标 RGB 调整相机的结果，需单独报告。测试 `tests/test_camera_residual.py`。 |
| export | `recon.io.export.export_scene`、`appearance reload`（命令）、`viewer.tools.prepare_web`、`scripts.truck.walkthrough.run_video` | checkpoint、相机和点云 → scene.json、全 SH PLY、cloud.ply、网页资产、MP4 | 检查 PLY 的数量、字段、渲染与 checkpoint 的逐帧差，再在同视角定位漂浮物。测试 `tests/test_scene_export.py`、`test_presentation_contract.py`。 |
| mesh / 仿真 | `scripts.truck.surface_asset.build/mesh_stats`、`geometry_score.evaluate` | 支持深度、相机 → TSDF、observed-raw.ply、简化 OBJ；重读 OBJ → rays.csv 和拓扑统计 | TSDF 使用 w2c，开发射线命中分上/下/中央。比较激光需固定目标坐标变换与采样密度。Truck 的重力方向及可行驶自由空间尚无测量。 |

## 三个坐标问题

1. **像素怎样变成点？** 对针孔相机，整数中心像素 $(u,v)$ 和光轴深度 $z$ 对应 $X_c=zK^{-1}(u,v,1)^T$。将其左乘 c2w 的旋转并加上相机中心，就得到世界点。若把同一个 z 当斜射线长度，画面边缘会向相机偏。投到邻图前要先用那台相机的 w2c。
2. **尺度从哪里来？** D 的 SfM 原始坐标先做平移、统一缩放，使训练稀疏观测的正深度中位数为 2 工作单位。深度网络的每窗尺度再由轨迹和共享帧拟合。令 `x=log(s)`，共享帧的可靠深度比 r 给出 `x_b−x_a=log(r)`；相机轨迹提供绝对锚。当所有窗口同时按相同比例伸缩时，窗间差分不变，轨迹锚的单位仍决定整体单位。
3. **训练为什么还要归一化？** 训练器从训练相机中心估计中心和半径，将已融合点和相机平移一起变到数值稳定的范围。导出时逆变换回工作坐标。Truck 的旧字段 `meters_per_unit` 在这个导出路径里保存每个归一化单位对应的工作单位，查看 `world_from_normalized.units` 与 `coordinates.gravity_alignment`。网页的显示上方向来自相机，物理重力仍需独立测定。

## 三次动手检查

- **相机。** 对同一相邻边，在 CSV 里筛选 `from_id=109`、`to_id=110`，分别看 B 和 D 的 `axis_turn_deg`，再看三对原照片对应的 B/D 转角。[三对原图](../experiments/baseline/jump_pairs.jpg) 历史两个前端都注册了 251 张，局部特征匹配并未排除全局轨迹翻转。[本轮从相机矩阵重算的边表](../experiments/baseline/camera_edges.csv) · [历史相机图](../../../../reports/truck_refined/figures/truck-sfm.png)
- **融合。** 打开图的同一行，按原图、深度、置信和多视支持顺序读取。在其他视角里用相机投影得到的预期 z 和当地观测比较，过阈值的邻居才提供支持。B 与 D 的支持率应分别用自己的 stride-2 候选数作分母。支持率衡量跨视图的一致性，绝对表面误差还需看激光评价。[历史深度与融合图](../../../../reports/truck_refined/figures/truck-depth-fusion.jpg)
- **渲染。** 查看第 248 帧原图、渲染与误差热图，指出一处近景漂浮物。3DGS 用光度误差更新位置、旋转、尺度、透明度与球谐颜色，根据屏幕梯度增密；有限视角里的颜色可以由错误深度的高斯拟合。再打开同一系统导出的碰撞射线图，检查哪些区域没有受支持的表面。[第 248 帧](../../../../reports/truck_refined/figures/truck-fixed-248.jpg) · [碰撞查询](../../../../reports/truck_refined/figures/truck-collision.jpg)

**供讨论。** 如果只把深度网格改成另一种分辨率，哪些 K、mask 和像素中心需要一同处理？如果关闭轨迹锚但保留所有共享帧，哪些尺度仍可辨识？两条轨迹重投影误差都低时，如何用相邻边、原图和激光参照判断全局错误？
