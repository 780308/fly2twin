# 从原始观测到可重开的机器人场景

[复跑入口](../../study/phase12/reproduce.md) · [结题与实测结果](../../study/phase12/README.md) · [阶段对照](../../study/phase12/images/pipeline.webp)

下图沿用 [Phase XI 数据流](phase11_pipeline.md#2-实测观测怎样生成画面和运动)，加入本轮的自动衔接、四格验证和副本恢复。灰蓝表示观测和源图，绿色表示复用的重建与评价环节，橙色表示 TUM 适配与地面机器人集成，深蓝表示验收和交付。虚线标出本轮未验证的直接显示路径。

[![Freiburg1 Room 复跑数据流](diagrams/04_phase12_runtime.svg)](diagrams/04_phase12_runtime.svg)

[Mermaid 源码](diagrams/04_phase12_runtime.mmd) · [固定条件和物理门](../../study/phase12/protocol.md)

## 哪些计算决定画面和运动

| 数据从哪里来 | 本轮执行的代码 | 交给下游的内容 |
|---|---|---|
| 时间索引、动捕、加速度、原始深度与照片 | [重新关联](../../scripts/phase12/model_survey.py) · [可复现地面拟合](../../scripts/phase12/ground.py) | 预先冻结的 362 个训练机位和两组各 91 个开发机位，光学相机到米制世界的变换。外观训练和 TSDF 只取训练观测。 |
| 训练观测 | [初始化与续训](../../scripts/phase12/model_training.py) · [导出重开](../../scripts/phase12/model_evaluate.py) | 独立的 H2 高斯场。沿用上游 [高斯投影](../../recon/gaussian/render.py) 与 [PLY 读写](../../recon/io/ply.py)，重新训练全部参数。 |
| 训练深度 | [RGB-D 融合](../../study/phase2/2026-12-01/M6_navigation/tum_rgbd.py) · [来源视角](../../scripts/phase12/appearance_sources.py) | 同一视觉面与 UV。源图分别取实拍照片或新 H2 在训练相机的渲染。C0 每个面一个来源，C1 在相同图集上做[逐纹素多视角融合](../../scripts/phase12/appearance_fusion.py)。 |
| 工程深度和新 TSDF | [通行证据](../../scripts/phase12/navigation.py) · [物理场景](../../scripts/phase12/navigation_assets.py) | 从 1,360 个原始深度时刻排除 91 个原开发时刻及 1 个不合格时刻。工程地图包含额外开发组的 91 个深度时刻。自由、占据、未知分开计数。复验固定航点，未有直接证据的未知格继续阻挡机器人。 |
| 地图、机器人 CAD、材质和新几何 | [组合 USD](../../scripts/phase12/appearance_package.py) · [原生录制](../../scripts/phase10/film/record.py) | 检查场景解析后的世界坐标、碰撞、贴图与轮关节。控制器用仿真真值算轮速，PhysX 在 120 Hz 下求解接触，每四个 tick 取一张 Hydra 原生画面。 |
| 相机、姿态、接触和取帧记录 | [逐帧核验](../../scripts/phase12/check_motion.py) · [来源实例](../../scripts/phase12/delivery_witness.py) · [离线复验](../../scripts/phase12/portable.py) | 新的独立动力学实走作为物理参照。取帧与实走逐时刻匹配，编码后完整解码。移动离线包后隐藏实验原目录，重开模型、USD 和每段影片。 |

## 如何读图

沿左支读取高斯模型的直接渲染分数。沿中间支路观察纹理转换后的效果。沿右支检查机器人能否按固定路线运行。20 个原生机位属于已知开发集，隐去机器人以匹配实拍参考。运动录像没有对应的实拍真值，按物理、可见性、实际相机和时间戳检查。

影片中的高斯外观经过纹理转换。完整高斯仍作为独立模型交付。该路径依赖实测深度、动捕与仿真真值，未覆盖纯 RGB 定位、无真值导航或真机部署。
