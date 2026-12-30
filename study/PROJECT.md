# Fly2Twin 项目全景与复现手册

[中文学习索引](README.md) · [实验结论与研究方向](RESEARCH.md) · [复核入口](#最短复核) · [换输入和恢复](#换一份数据) · [版本地图](#版本地图)

## 几分钟看懂项目

我们想知道，把一个空间采集一遍以后，机器人能从重建资产里获得哪些可信的信息。项目从复现无人机重建出发，最后把问题落到**同一空间的几种表示各能支持什么任务**。

- **先看资产。** 有米制 RGB-D、标定和位姿时，先做能重开的照片网格 A。需要合成新视角 RGB，再评估完整高斯 C。碰撞、支撑和未知区另从观测建立。外观完整的墙并不能证明地面可通行。
- **再看机器人。** TUM Freiburg1 Room 在 Isaac Sim 5 上完成了有接触、有轮关节的实走。控制器使用仿真真值。片中看到的原生画面、离线高斯渲染、由相机估计的位置属于三个不同产物。项目还没有把后面的单帧定位接成实机自主导航。
- **最后看反例。** ICL 合成客厅中，低机位观测显著改善了网格和检索，局部定位却少对一帧，静态通行还新增误放。新房间的位姿核验也能改善总分，却过不了跨路段要求。保留分层 M36 采集基线和 AlexNet V00 + 室内 LoFTR + B0，InLoc 迁移只作研究对照。
- **继续开发只用 `main`。** 旧实验按下方固定提交复核。服务器从主线仓库的同级目录 `fly2twin_work/maintenance/closeout_20261230/INDEX_CN.md` 取回资产和环境。该清单留在本机。仓库可单独完成像素练习、封存复算与代码阅读。

建议先看 [TUM 原生实走和同一物理时刻的两路影片](https://780308.github.io/fly2twin/showcase/phase12/)，再看 [20 秒同姿态对照](phase13/media/fr1_onboard.mp4) 和[一帧定位反例](phase17/LEARN.md)。下载相邻资源后可用 [Phase XIII 离线回放](phase13/replay/README.md)。完整场景、权重、原始数据与未公开交付不随 Git 分发。

![同一组 TUM fr3 确认机位的多种视觉表示，配对方式见第十三阶段](phase13/images/fr3_confirm.jpg)

## 资产如何流动

实线表示存在实际产物的连接，分属不同实验。虚线表示可选计算或独立评分。图中没有从定位结果回到控制器的箭头。旧 TUM 训练与仿真走专用脚本，右侧低机位定位使用另一组既有场景。维护版 CPU 点云停在重开检查。

```mermaid
flowchart TD
  P["照片或视频"] --> S["COLMAP 或 GLOMAP 位姿"]
  O["外部相机或带标定的机体轨迹"] --> K["光学相机 c2w 和 K"]
  S --> K
  P --> V["学习深度或窗口回放"]
  K --> F["窗口定尺度与多视融合"]
  V --> F
  R["已关联的 RGB-D 与米制位姿"] --> D["单位与射线转换、曝光配准"]
  D --> T["注册深度融合"]
  K --> T
  T --> E["CPU 点云导出和重开"]
  F --> E
  F -.-> G["gsplat 训练与完整 SH3 导出"]
  R --> H["TUM 专用测量和训练划分"]
  H --> G
  H --> M["TSDF 表面与照片投影 A"]
  H --> B["观测支撑、碰撞、未知区"]
  G --> C["直接高斯渲染 C"]
  C -.-> A["把渲染图烘焙到网格"]
  M --> U["USD 视觉层"]
  A --> U
  B --> L["独立物理层"]
  U --> I["Isaac Sim 轮驱与传感器"]
  L --> I
  GT["仿真真值反馈"] --> I
  W["原模型 W 与预定机位"] --> J["建图观测"]
  J --> N["重建并重开照片网格 A"]
  N --> Q["参考图、相机和可用的深度"]
  W --> X["独立低机位查询 RGB"]
  X --> Z["检索前五、匹配、反投影和 PnP"]
  Q --> Z
  Z --> Y["选择或可选核验，封存盲结果"]
  Y -.-> Score["独立评分与逐帧复查"]
  Truth["查询真值"] -.-> Score
```

### 从作者实现到我们的改动

以 Git 父子关系为准。[本仓库末次上游同步](https://github.com/780308/fly2twin/tree/9e09834402b84417653a1193d400f82f6fa4e079) 的说明是 `Sync with research repository 37caaca`，紧接着的[本地研究起点](https://github.com/780308/fly2twin/tree/877207d517a49caaedbd6977983d349ed21ad4a2)加入 Counter、S20 和仿真。复现时另有两种版本号。[冲刺的资料核对](sprints/2026-12-01/observations/literature_notes.md)记录了作者仓 `5c2961be…`，[第十一阶段源码对照](../docs/pipeline/phase11_pipeline.md)使用 `189ad7af…`。它们分别是阅读时的快照。原始设计见[中文首页的上游部分](../README_zh.md)和 [ZKHC-Lab 原仓库](https://github.com/ZKHC-Lab/fly2twin)。

| 环节 | 沿用 | 本项目验证、替换与限制 |
|---|---|---|
| 采集与位姿 | [ROS1 机载链](../ROS_Compatibility_layer/README.md)的运动关键帧、FAST-LIO 和相机标定。离线也可从图像求位姿 | 用既有 SfM、增量式 COLMAP、视频 GLOMAP、外部相机与 TUM 动捕。S20 时间域核对保留失败。未在 Jetson 上重新飞行或验证现场自主控制 |
| 深度与表示 | VGGT-Omega 默认首窗 40，后续 30 新帧与 10 帧上下文。[共享尺度与融合](../recon_core/README.md)后可做 gsplat 和高阶球谐渲染 | Counter 用 PGSR 教师深度，Truck 用公开 VGGT-1B。TUM 用测得的 Kinect 光轴深度、独立测量和 TSDF。维护版增加已配准 RGB-D 输入与 CPU 导出。教师输出不能当测量真值 |
| 资产与仿真 | [离线重建](../recon/README.md)、[查看器](../viewer/README.md)和飞行策略评估接口 | 加入外观与物理层分离、光源和纹理来源核对、差速轮驱、机器人视角。外部飞行策略及权重仍有单独的依赖条件 |
| 消费者验证 | 固定相机新视角、点云和相机重开 | 加入逐像素溯源、静态误放、配对实走、低位检索、单帧 PnP 和核验。三个消费者分别评分，没有统一的安全合格证 |


### 去哪里改代码

| 入口与关键文件 | 输入、输出和后端边界 | 失败时先查 |
|---|---|---|
| [CLI](../recon/cli.py) → [配置](../recon/config.py) → [编排](../recon/pipeline.py) | 以 YAML 路径为基准，选 manifest、视频、机载交付包之一。普通流程依次 prepare、pose、depth、fuse、train、eval、export。CPU 点云跳过 train 和 eval | 未知键、重复 YAML 键和互斥参数。输出根、配置与失败回执见[恢复](#失败与恢复) |
| [输入适配](../recon/input_contract.py)、[变换](../recon/geometry/transforms.py)、[运动关键帧](../recon/keyframes/selection.py) | 帧 ID、纳秒、分辨率、RGB8、相机和划分 → `prepare/inputs.npz`、`manifest.json`、`selection.json`、`intake.json`。版本 1 要求已经去畸变的光学相机 | 区分时间域，显式给出机体到相机的变换约定。保留训练和留出 ID。极少视角或低纹理不能保证恢复位姿 |
| [位姿](../recon/poses/pipeline.py)、[视频适配](../recon/video/stages.py)、[尺度](../recon/poses/metric.py) | 有 c2w 用外部位姿，无位姿默认增量 COLMAP。可指定 GLOMAP，需 PyCOLMAP。可选 XFeat 与 BA 依赖显式权重。`pose/cameras.npz` 与 `report.json` 给出相机、单位与来源 | 部分注册显式失败。相机高度是尺度假设，不能写成实测。历史视频有独立归一化与 K 缩放约定 |
| [窗口与推断](../recon/depth/backends.py)、[窗口回读](../recon/depth/cache.py)、[已注册深度](../recon/depth/registered.py) | Omega 需要源码、权重和 CUDA。预存窗口需要 ID、唯一新帧归属、z、置信度和外参。实测后端只读取训练深度。两条路径都给融合提供光轴 z 与有效掩码 | 查 `depth/source.json` 和每帧的 `depth/report.json`（注册输入）。编码值的单位、无效样本、曝光时刻、K 和配准顺序 |
| [窗口尺度](../recon_core/scale.py) → [多视支持](../recon_core/fusion.py) → [缓存](../recon/fusion/cloud.py) | 学习窗口走轨迹与重叠约束，实测深度走已知米制。输出 `fuse/initial.npz` 的 XYZ、RGB 及 `fuse/cache`。可选回访只用于窗口链 | `fuse/report.json` 的有效像素、空帧 ID、体素单位和点数。支持不足保留失败 |
| [训练](../recon/gaussian/train.py)、[评估](../recon/evaluation/evaluate.py)、[导出](../recon/io/export.py)、[重开](../recon/io/scene.py) | 高斯训练需匹配的 Torch、gsplat、fused-ssim 和 CUDA，感知评分还需 LPIPS 权重。CPU 方案只导出 `cloud.ply`、`cameras.npz` 和 `scene.json`。完整高斯另含 `gaussians.ply` | 明确固定相机与事后对齐。预览 splat 只含直流颜色。完整 SH3 重开和点云重开有不同要求 |
| [TUM 分阶段入口](../scripts/phase12/stages.py)、[参数](../scripts/phase12/server.json)、[外观](../scripts/phase12/appearance.py)、[通行](../scripts/phase12/navigation.py)、[拍摄](../scripts/phase12/film.py) | 专用 TUM 关联、训练、TSDF、纹理、支撑面、碰撞 USD、PhysX 和原生拍摄，详见[流程图](../docs/pipeline/phase12_pipeline.md) | [运行环境](../scripts/phase12/runtime.py)固定若干软件及数据目录。需检查 USD 子层、纹理、物理尺度、参考路线和同一 tick |
| [多场景资产](../scripts/phase13/pipeline.py)、[传感器](../scripts/phase13/observe.py)、[低机位](../scripts/phase14/observe.py)、[独立物理回归](../scripts/phase14/compare_physical.py) | 同一光心、内参和姿态下比较网格与完整高斯。场景 W 或实测深度另作独立参考。C 的颜色、alpha 和深度分开验 | 阴影、孔洞、离开采集轨迹、无支撑区。视觉改进不能解除物理否决 |
| [采集选择](../scripts/phase15/decision.py)、[图库](../scripts/phase16/gallery.py)、[成对匹配](../scripts/phase16/pairs.py)、[路径](../scripts/phase17/paths.py) | 建图帧形成资产，虚拟图库另定，检索筛选前五。匹配用 X 或 SIFT，参考 z 提供三维点，PnP 给查询位姿 | 先查是否有合适参考，再查候选是否被检索到，最后查估计和选择。查询真值只用于独立评分 |
| [盲推断](../scripts/phase17/deploy.py)、[在线输入](../scripts/phase17/online.py)、[策略](../scripts/phase17/policy.py)、[复算](../scripts/phase17/portable.py) | 新命令将历史资产只读挂载，验证子进程、输入和结果摘要。`poses.json` 保存逐查询响应，`blind.json` 绑定结果 | 无解、证据不足、仅评分、拒绝、放行分别统计。用 `legacy_status` 解释旧版，不接管机器人控制 |

## 一路解决了哪些问题

### 为什么先查相机、时钟和深度

[早期周报](../reports/weekly/2026-11-29/README.md)从公开 Counter 的 80 个训练视角、30 个评价视角开始。在既有 PGSR 教师和 SfM 条件下，关闭回访、训练 2,000 步得到 22.39 dB。自采 S20 outdoor1 的固定八张开发图从 10.21 到 15.73 dB，关键变化是加入有深度支持的观测。两组输入与相机来源不同。

[Truck](../reports/truck_refined/README.md)有 251 张图参与注册，220 张训练、31 张冻结开发。增量 COLMAP + VGGT-1B 的 D 训练终点直接作为交付 E，15,000 步、1,117,101 个完整高斯。[冲刺](sprints/2026-12-01/final_report.md)将展示模型与静态碰撞表面分开交付。[II](phase2/2026-12-01/final_report.md)保留增量 D、共享窗口尺度、深度权重 0.1 和最小支持数 2。弱轨迹窗口不会因为有网络输出就自动获得米制。

[III](phase3/2026-12-05/final_report.md)在自采九楼核对 RGB Header 与 MCU 拍摄事件，仍没有通过视觉绑定。消息时间一致不足以证明位姿和实际曝光同步。[IV](phase4/2026-12-08/final_report.md)采用 Windsor 512×288、15,000 步主资产。176 图参加 SfM，154 图进入训练，22 图是开发相机。它们可以比较同相机渲染，不能检验完全未知的相机重建。

### 为什么实走和画面必须分开验

[V](phase5/2026-12-08/final_report.md)从九楼 Livox、FAST-LIO 与重力还原 free、occupied、unknown，用运动学代理跑路线。[VI](phase6/2026-12-08/final_report.md)换成轮关节接地的差速底盘，[VII](phase7/2026-12-10/final_report.md)在 Isaac Sim 三维场景上演示闭环、掉头与在线避障。实测数据提供环境，机器人和反馈来自仿真。未完成的人工审片和实践仍按[课程原记录](phase7/2026-12-10/teaching/ISAACSIM_SCENE_TO_ROBOT_TUTORIAL.md)处理。

[VIII](phase8/experiment_report.md)把实拍的 TUM 房间和动力学机器人放在同一时间轴。[IX](phase9/2026-12-11/final_report.md)从 2,000 步检查点恢复，T3 通过新增 91 帧的质量门。两次 TUM 轮驱各走 1.517112 m，原场 10 m 目标未完成。King’s Hall 长路线是异场景回退。

[X](phase10/README.md)发现完整高斯在 20 个同机位的 LPIPS 优势没有等幅传给单层表面纹理，原生完整高斯显示也没有通过多机位门。[XI](phase11/README.md)的照片校色仅使 20 个机位的感知误差下降 1.22%，未达到原生升级条件。保留 M-RGB。这个结果把问题从“多训多久”转到了“渲染信息怎样传进资产”。

[XII](phase12/README.md)正式 `run_003` 使用 362 个训练机位，物理和通行另有 1,268 帧观测。两条 602 帧、1080p30 原片由真值反馈和 120 Hz 轮驱生成。一条用照片 C0，另一条将同次训练的高斯渲染图烘焙进 C0。下面是同机位的表面对照，可沿[一个纹素的记录](phase12/trace.json)追到三角面 434789 和 tick 412。

![第十二阶段同一额外机位的表面与纹理对照](phase12/images/extra_056_comparison.webp)

**工程复现通过，正式总评 PARTIAL。** `run_004` 在空目录完成 25 个阶段。`run_003` 的 H2 在 182 个已知开发机位上预测覆盖 98.8168%，小于 99% 门槛，数值只过 4/5。两路多视角 C1 在 20 个固定机位均未晋级。详见[数值核对](phase12/audit_notes.md)、[外观消融](phase12/appearance.md)、[复跑](phase12/reproduce.md)。这是当时的训练和实走结果。本轮做了交付校验、视频全片解码、场景重开及小规模重建。


### 为什么把研究重心转向机器人观察

[XIII](phase13/README.md)把照片网格 A、高斯出图再烘焙 B、完整高斯传感器 C 放在同一相机上比较。两个实拍房间共 100 个机位上 C 有感知画质优势。在新真实房间自动找到的保守路线只有 25 cm。手持机位的检索证据不等于低机位可通行。可从[一条像素射线](phase13/learn/02_coordinates.md)和[三种表示的原始评测](phase13/README.md)入手。

[XIV](phase14/README.md)才固定 ICL-NUIM 合成场景的机器人光心。把 362 个高位观测中的 90 个换成 18 cm 低位，网格 Q20 从 47.17% 到 92.76%。分母为独立参考有首交的全部像素，有预测且光轴深度误差 ≤20 cm 才达标。Top-1 从 16/40 到 25/40，局部成功从 11/40 到 10/40。独立物理回归在确认自然、确认诊断、原公开回归中分别新增 1/12、1/8、1/57 个真实阻塞路径的误放。**原保护路线通过，静态误放检查失败，不能换掉原碰撞层。**

[XV](phase15/README.md)将低位预算固定为 36。ICL 开发集 M36、几何 G36 各正确 40/40，任务驱动 T36 为 34/40。保留分层方案。同一条件下有优势的 LoFTR 到 King’s Hall 原检索却是 0/40。[XVI](phase16/README.md)当时的整库诊断显示，两批大厅各 40 张查询都有可解参考，但原 AlexNet V00 前五搭配 LoFTR 只正确 0/40、1/40。于是把“图库里有解”“进了前五”“选中正确解”分开计数。远景有助于大厅检索，对核验缺少同样的净收益。本轮没有重做整库搜索。

[XVII](phase17/README.md)在原模型 W 生成查询，在重建网格 A 取参考。新房间 Van Gogh Room 用 362 帧 M90 建图，主比较 AlexNet V11 + X。严格门下 B0 正确 30/40，V-held 32/40，InLoc 式重排 34/40，前五可解上限 36/40。机会只分布在两段，过不了三段受益门。困难路线 30/40 无解，SIFT 回退多给 10 个位置，5 对、5 错，含 3 个严重错误。下面的同一帧有三个候选，先看内点与重投影误差，再对照真值。不能把低重投影误差当作安全许可。

![同一低位查询的不同参考与位姿判据](phase17/evidence/figures/anchor.png)

## 最短复核

以下命令都从仓库根运行。Git 完整历史与服务器资产是两类依赖。先跑只需要本地 Git 对象和 Python 的检查。

```bash
python3 -B -S -m scripts.phase13.lesson pixel
bash maintenance/validate17.sh
```

第一条在空环境变量和标准库模式下测得 `raw 12455 → 2.491 m`，机器人像素约 (322.734, 237.681)。第二条已用 CPython 3.10.12 在干净检出离线验证。它临时检出 `115f9dd5274e9210455f24e555228464864d9c18`，执行[原脚本](https://github.com/780308/fly2twin/blob/115f9dd5274e9210455f24e555228464864d9c18/scripts/phase17/server/validate.sh)，复算 XVI 与 XVII，并只移除自己建立且确认干净的树。XVII 覆盖 1,600 条条件查询、8,000 个候选和 54,320 条策略记录。它们包含相同照片的重复条件。

历史[封签](https://github.com/780308/fly2twin/blob/115f9dd5274e9210455f24e555228464864d9c18/scripts/phase17/seals.py)涵盖冻结模块、其他 Python 文件以及 `scripts/phase12/server.json`。在新代码上直接跑旧 `scripts/phase17/server/validate.sh` 会触发保护，使用上面的隔离命令。浅克隆缺对象时先取完整历史。不要更新旧摘要或换解释器后忽略差异。

### CPU 从真实输入到点云

服务器已有 `../fly2twin_work/environment/native/bin/python`。另在全新 CPython 3.11.16 环境实测只需 `numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 PyYAML==6.0.4`。生成器读取 Phase II 的 `m6_public_rgbd_01` 原始 PNG 和测量文件，可用 `--dataset`、`--survey` 指向它们的等内容副本。沿用该次测量的配准针孔近似、525 px 焦距和地面对齐动捕。只打开 34 张 RGB 与其中 27 张训练深度，留出深度不进入融合。

```bash
p=../fly2twin_work/environment/native/bin/python
work=$(mktemp -d)
"$p" -B -m maintenance.tum_sample --out "$work/sample"
cfg="$work/sample/recon.yaml"
"$p" -B -m recon.cli run --config "$cfg"
root=$("$p" -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["root"])' "$work/sample/results/latest.json")
"$p" -B -m recon.cli inspect-scene "$root/export"
"$p" -B -m recon.cli run --config "$cfg" --only export
```

应看到 45,944 个米制点、27 个训练相机和 7 个留出相机。重复导出验证五个阶段后均显示 `cached`。样例拒绝覆盖已有目录。`$root/export` 可单独复制重开，含 XYZ、颜色、相机、位姿及米制来源。它不含可供 Gaussian 查看器使用的外观或可供 PhysX 使用的碰撞面。

### 从已有资产到直接盲定位

在配置好的服务器使用 [四帧样例](../maintenance/robot_smoke.py)。需 Linux、bubblewrap、已有场景及图库、模型与相应环境。脚本将新目录映射成独立输出，实际盲进程沿用隔离规则，完成后另读真值评分。用子 shell 加载旧环境，避免它改变当前终端。

```bash
(
  set -e
  source ../fly2twin_work/phase17_pose_verification/env
  nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
  work=$(mktemp -d)
  "$C" -B -m maintenance.robot_smoke --out "$work/x" --batch room17 --tool X
  "$C" -B -m maintenance.robot_smoke --out "$work/sift" --batch room17 --tool SIFT
  echo "$work"
)
```

换用 `route17` 或加 `--blur 1.5`、`--blur 4` 可重复下表条件。每次使用新 `--out`。X 沿用服务器 GPU 锁。主机余量不足时先等设备可用。`runs/sample/poses.json` 可逐帧看结果，`pool/candidates.json` 看前五，`sample.launch.json` 看退出码、产物摘要和时间。机器人查询为 W 的合成图。它与前面的 TUM Kinect 小样没有串联。


## 换一份数据

1. 先选入口。[注册 RGB-D](../configs/registered_rgbd.yaml) 用已有相机，[纯图像](../configs/image_only.yaml)求位姿，[手机视频](../configs/phone_video.yaml)带相机高度假设，[S380](../configs/s380.yaml)仅示范一个装配的外参与时间差。`drone_with_poses.yaml` 是待合并路径的配置片段。
2. 从上面样例的 `frames.json`、`split.json` 和 `recon.yaml` 开始。对照[字段表和样例](../recon/docs/INPUTS.md)。新数据直接用通用 CLI。`maintenance.tum_sample` 固定核对旧测量与原图摘要，只为生成可比小样。
3. 清单版本为 1。每行有唯一整数 ID、纳秒时间、RGB8 路径与齐次位姿。按 ID 排序后时间递增。`c2w` 将右、下、前的相机点变换到声明的世界系。`w2c` 先求逆，毫米平移除以 1,000。若单位为 `relative`，禁止要求实测米制。未去畸变、不同光心且未配准的深度，要先用真实标定处理。
4. 原图裁剪先减左上角偏移，半整数像素中心先减 0.5，再按 `cx' = (cx + 0.5) × sx − 0.5` 及 y 方向同式缩放主点，焦距乘相应比例。图像文件须与交付尺寸一致。深度可为 m、mm 或给出 `scale_to_m` 的编码值。射线距离除以归一化视线长度得到 z。零、负值、非有限值和显式掩码外的像素留空。
5. 同一时钟下明确 `max_time_delta_ns`。若深度与 RGB 曝光时位姿不同，给 `depth_pose`，用前向投影和最近 z 处理遮挡。没有该字段意味着数据提供者已把深度配到 RGB 时刻。建议**先按原分辨率配准，再缩放**。自洽却标错的单位、时钟与外参需要独立测量才能识别。
6. 换模块时保留帧表和划分。例如果已有相机和匹配的预测窗口，将 `depth` 整段切到 `backend: omega`，提供 `cache` 和窗口实际 `resolution`，移除注册后端专用字段。要改回实测，指定 `backend: registered` 和清单中的训练深度，去掉窗口与权重。两者可共用 `export.representation: point_cloud`。相同 28 帧上实测共用 prepare 和 pose，预测窗口与 Kinect 分别导出 50,617 与 76,332 点。这只能说明能交换后端。

机载交付包走 [delivery 适配器](../recon/io/delivery.py)。它核对帧表和位姿的长度、ID、已给出的时间戳、图像尺寸和包内摘要。旧包摘要表为空仍会按实际读取的图像和相机建立缓存记录，`prepare/delivery.json` 中的 `verified_hashes=0` 表示无法与生产方摘要比对。不能叠加无关的外部相机后沿用包的米制来源。提供逐帧 CameraInfo 时，尺寸、内参与位姿包须一致，畸变须已校正。这里实测了[两帧夹具](../tests/test_delivery_input.py)与独立的三帧 CLI，未重飞无人机。

### 失败与恢复

旧版按整份配置定位目录，某些单阶段执行只看到前置完成标记就继续。一次 TUM 弱轨迹运行失败后，旧 `latest.json` 仍指向它。维护版用[阶段回执](../recon/cache.py)记录相关配置、输入字节、标定、模型、代码、环境和父阶段产物清单。旧结果保留在原位，旧空标记不能作为新版缓存。修改导出标题无需重算融合，点云任务不依赖高斯训练轮次。

```bash
"$p" -B -m recon.cli run --config "$cfg" --through fuse
"$p" -B -m recon.cli run --config "$cfg" --only export
"$p" -B -m recon.cli run --config "$cfg" --through export --repair
```

- `--through` 建立缺少的上游。`--only` 先校验整条前置链。若选择点云，明确请求 train 或 eval 会失败。查看 `latest.json` 的 `stage` 再打开对应 `root`。它指向最近一次**成功请求**，可能只到 fuse。
- 查 `.stages/<阶段>/<指纹>/<尝试>/identity.json`、`failure.json` 与 `result/complete.json`。命令行在载入配置和列输入时也可能提前报错。进程被强杀后可能只有部分文件，重发原命令会在新尝试继续。确认证据已保存后，用 `--repair` 重建损坏阶段。不要直接写入运行视图，链接指向阶段产物。
- 保留输出根内部的相对链接以及外部源文件。换根时部分含绝对引用的阶段会重建。原件不可变要求也适用于外部缓存。在读文件前登记状态，散列后和发布前复查上游输入、源码与产物的文件身份、大小和变更时间。已测融合期间原图被改写、删除、同长度同修改时间替换或位姿报告被改写，均中止发布。独立进程在首张图已读、其余文件尚在散列时替换该图，旧实现仍发布，Counter 的 25,264 点中有 6,153 点颜色改变而坐标完全相同。修复后在准备阶段拒绝，最近成功记录不动。单输出根锁不能阻止外部写入，网络盘元数据可见性也有差异。替换同版本号的本地编译依赖时，显式更新 `dependency_revision` 并重启进程。
- 已实测 SIGKILL 中断、损坏上游相机与导出视图、同命令重跑。旧成功指针保持有效，损坏时拒绝，修复后可重开。独立复核还复现并修正了三个错误。静止段 `[0,0,2]` 米不再被插成 `[0,1,2]`，小数划分索引 `1.7` 不再混入整数测试集，复制后的 2 m 深度不会从旧目录误读已变为 3 m 的文件。详见[时间测试](../tests/test_pose_timeline.py)、[输入反例](../tests/test_input_guards.py)和[中断测试](../tests/test_stage_recovery.py)。

### 读定位结果

B0 按原有解排序并返回赢家，默认没有拒绝门。`schema_version=2` 中，`has_solution` 表示有位姿解，`evidence_sufficient` 表示评分证据是否足够，`scored` 表示实际评分。`gate_executed=false` 时 `gate_passed=null`。`return_allowed` 只表示该策略能否输出位姿。沿 `reason` 查失败，沿 `original`、`final`、`final_tool` 查改变。`legacy_status` 保留旧文本。旧 `VERIFIED_RETURN` 可能仅代表算出了分数。

| 典型状态 | 如何解释 |
|---|---|
| `NO_POSE` | 没有可返回候选。查匹配、深度支持和 PnP，不得代入零位姿 |
| `UNVERIFIED_RETURN` | 原规则返回或证据不足时保留原解。未评分的 B0 也没有“证据充分”的判定 |
| `SCORED_RETURN` | 完成评分并返回。未运行拒绝门 |
| `GATE_PASSED_RETURN` | 对该候选执行过指定门且通过，仅在相应实验策略下成立 |
| `REJECTED` | 依明确的拒绝条件扣留结果。与“求不出解”分别计数 |

[语义测试](../tests/test_pose_contract.py)包含空支持、单解、无解、阈值、拒绝和回退。两套 VLFeat 必须连同其运行路径保留。服务器 `phase17_pose_verification/components` 下，`libphase17_vlfeat.so` 读 `src/vlfeat/bin/glnxa64/libvl.so`，`libphase17_vlfeat_inloc.so` 读 `src/inloc/functions/vlfeat/bin/glnxa64/libvl.so`。本轮清空 `LD_LIBRARY_PATH` 后在独立进程实际加载并核对映射。用 [组件夹具](../scripts/phase17/components/fixtures.py)复验时，MeshLoc 表使用 `rebuild_002/meshloc_fixture.tsv`。上层旧同名表缺少用例。

```bash
(
  set -e
  source ../fly2twin_work/phase17_pose_verification/env
  d="$R/components"
  out=$(mktemp -d)
  for lib in libphase17_vlfeat.so libphase17_vlfeat_inloc.so; do
    env -u LD_LIBRARY_PATH ldd "$d/$lib" | grep libvl
    "$C" -B -m scripts.phase17.components.fixtures --vlfeat-bridge "$d/$lib" \
      --meshloc-tsv "$d/rebuild_002/meshloc_fixture.tsv" --output "$out/$lib.json"
  done
)
```


## 维护版实测

**先固定基线再改代码。** 对照基线为 XVII 原提交。重建随机种子 20261230，定位沿用排名种子 918286、PnP 种子 13。重建数组比较 dtype 和字节，定位逐项核对 ID、排名、解、赢家、返回与错误类，浮点绝对容差 1e−9。下列结果来自小规模工程回归。这里没有重训 3DGS，没有重新录制 Isaac，也没有用确认真值调参。

### 窗口回放与真实深度

| 输入与处理 | 原样 | 轻扰动 | 强扰动 |
|---|---:|---:|---:|
| TUM 已有 VGGT 窗口，起始 28 帧，旧版与维护版融合点数相同 | 50,617 | 39,606 | 491 |
| 上述有效像素率，以 28 × 392 × 294 为分母 | 49.621% | 15.785% | 0.091% |
| Counter 的 PGSR 相对尺度深度，起始 12 帧，旧版与维护版融合点数相同 | 25,264 | 14,315 | 54 |
| 上述有效像素率，以 12 × 384 × 256 为分母 | 41.998% | 12.336% | 0.075% |

- TUM 原来的 K000/K001 组合没有足够的 0.30 m 轨迹锚，拒绝结果保留。按既有轨迹条件换用 K002/K003，首窗承接边界上下文。Counter 取 12 个训练视角，深度和 alpha 来自既有教师，时间按帧序合成。两套原样输入从帧、位姿、K 到尺度、深度、掩码、点与颜色一致。扰动组的点和颜色也逐字节吻合。旧流程比较到融合，现行流程另导出并重开点云。另在 CPU 读回 TUM、Counter 的历史完整模型，分别为 877,965 与 420,198 个 SH3 高斯。
- 轻／强分别移除原序列中位置 9 或 5、9、20、25，忽略超出序列长度的位置。因此 TUM 少 1／4 帧，Counter 少 1／2 帧。时间抖动上限 2／8 ms，深度孔洞率 10%／25%，相对高斯噪声标准差 0.8%／2%，RGB 模糊 σ 为 0.8／1.8 px，亮度乘 0.85／0.65。窗口深度已算好，RGB 改动不重新触发网络。复合扰动不能归因到某一项。强扰动后仍会生成 PLY，点数和空间支持已严重退化。
- 在相同的 CPU 和单线程数值设置下，旧版／维护版轻、强两次到融合的单次墙钟，TUM 约 1.35／1.46 s、1.27／1.39 s，Counter 约 0.85／0.93 s、0.73／0.82 s。额外校验有成本。

**另一条实测来自原始 Kinect。** 取冻结调查表 ID 0–33。留出 7 帧，投影到 320×240 的深度相机，最近 z、一像素半径。参考为 0.3–4 m 内的 429,626 个测量像素。命中要求有预测且光轴差 ≤5 cm。误差分位数只看双方有效处。训练有效率分母始终为 27 × 320 × 240，缺帧也占分母。

| 输入 | 训练帧 | 训练有效率 | 点数 | 留出覆盖 | 5 cm 命中 | 交集误差 P50 / P95 mm | 到导出 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原样 | 27 | 80.313% | 45,944 | 87.390% | 69.800% | 18.57 / 241.15 | 1.48 |
| 轻扰动 | 26 | 69.512% | 51,398 | 90.860% | 69.317% | 24.68 / 218.30 | 1.39 |
| 强扰动 | 23 | 50.961% | 47,746 | 91.066% | 61.418% | 34.42 / 172.93 | 1.29 |

**多出点不一定更准。** 当邻居投影到孔洞时，原规则仍将它计入可见次数，使支持要求变严。消融 `fusion.ignore_missing_support: true` 只统计有正深度的邻居，仍要求至少一次一致支持。上述三行依次变为 70.058%、69.735%、62.276%，配对增加 0.258、0.418、0.858 个百分点。交集 P95 也依次升至 245.62、221.79、173.25 mm。单一房间、支持区域会变，保留为注册深度可选项，默认关闭。

### 怎样判断等价

- 清单反序、换路径、m ↔ mm、c2w ↔ w2c、光轴 z ↔ 射线距离。预设位姿最大差 1e−11，K 最大差 1e−10 px，z 最大差 2e−6 m。实际位姿最大差 4.45e−16 以内，K、z 和掩码无差，两组点云双向 3 mm 内覆盖 100%。裁剪和半整数中心另有[自动化测试](../tests/test_registered_rgbd.py)。
- **先缩小再做曝光配准没有通过等价门。** 实图减半并同步 K，投影栅格 K 与原样完全一致，掩码仍差 22,969 像素，导出 46,084 点。双向最近点 3 mm 内只有 44.21%／44.34%，低于事前的 99.5%。固定分母命中 69.937%。随后单独按全分辨率反投影、投到 RGB 时刻并选最近 z，再按相同像素中心缩小，恢复为 45,944 点，掩码、z、点和颜色均完全一致。这次排查解释了次序效应，保留原失败。
- 错单位、时间差 106.142 ms 超过 25 ms、重复 ID、未知尺度、畸变声明矛盾、损坏 RGB 和整帧零深度的七组实测均拒绝。故意提供不可读的留出深度仍能重建相同的 45,944 点。只在独立评分时读取留出测量。

### 直接盲定位回归

X 和 SIFT 各在两批上重跑 4 张既有 18 cm 查询。每批每段取一张，依次为 `new0_00`、`new1_08`、`new2_03`、`new3_06`。固定相机 640×480、96 图、AlexNet V00 前五、B0，只变查询模糊或匹配器。以下每格分母均为 4，按 **返回 / 常规正确 / 严格正确 / 严重错误** 排列。常规为同时 ≤0.5 m 与 ≤30°，严格为同时 ≤5 cm 与 ≤5°，严重为 >1 m 或 >60°。

| 场景与工具 | 原样 | σ 1.5 px | σ 4 px |
|---|---|---|---|
| Van Gogh Room · X | 4 / 4 / 2 / 0 | 4 / 4 / 3 / 0 | 4 / 4 / 3 / 0 |
| Van Gogh Room · SIFT | 3 / 3 / 3 / 0 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 |
| ICL 困难路线 · X | 1 / 1 / 1 / 0 | 1 / 1 / 1 / 0 | 1 / 1 / 1 / 0 |
| ICL 困难路线 · SIFT | 1 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

48 条条件查询来自 8 张不同原图，240 个候选。旧版与维护版的排名、匹配、解、选择和全部评分相同，位姿最大差为零。各条件拒绝数均为零，未返回的是无解。原版、维护版、干净检出再跑的 12 次启动合计分别为 246.924、243.602、242.701 s，单次测量不作加速结论。SIFT 在模糊下明显失解。困难路线错解消失同时失去全部返回，不能解释为风险下降。

本节服务器证据以 `fly2twin_work/maintenance/closeout_20261230/` 为根。`recon/protocol.json`、`recon_check/metrics.json`、`recon_check/registration_order/checked.json` 与 `recon_check/switch_recovery/` 对应重建。`robot/protocol.json`、`robot/paired.json`、`replay17/compare.json` 对应直接盲跑。`review/` 下保留独立验收、小数划分、轨迹和复制根的前后对照。测试输入和输出不写入历史回执目录。


## 版本地图

`main` 是开发入口。旧主线 `5e3eab9…` 到 XV、XVI、XVII 连续只前进 19、21、12 个提交，整合时一次快进，随后提交维护改动。以下三条远端研究分支及本机同名工作树均留作追溯。

| 保留的远端入口 | 用途 |
|---|---|
| `research/phase15-task-driven-real2sim-2026-12-29` | 观测选择和匹配器对照 |
| `research/phase16-localization-retrieval-2026-12-29` | 大厅检索诊断和采集回归 |
| `research/phase17-pose-verification-2026-12-29` | 盲跑协议、原始代码、封存结果 |
| `gh-pages` | 独立的[展示站](https://780308.github.io/fly2twin/)，不参与源码合并 |

本地 `local/phase9-*` 保存 IX 和任务材料，`research/phase10-*` 至 `research/phase12-*` 绑定原生拍摄、诊断与复跑路径。`local/phase13-*`、`local/phase14-*` 对应跨场景和低机位复核。**名称为 `research/phase9-tum-3dgs-long-patrol-s20-metric-2026-12-11` 的远端历史标签实际到 XII。** 用下列固定链接或[可机读的完整 SHA](catalog/coverage.json)取回实验，勿按标签中的数字推断。

| 实验快照 | 固定版本 |
|---|---|
| 周报、Truck 与冲刺 | [early · 69a38c38](https://github.com/780308/fly2twin/tree/69a38c381083ea61867e6cf852be31ff2521485a) · [truck · f25cb8ae](https://github.com/780308/fly2twin/tree/f25cb8aeee06c49dd95d85be5f0450af6edb788f) · [sprint · 5e15bd17](https://github.com/780308/fly2twin/tree/5e15bd174be190fca433ca10e472faf314441cd3) |
| 相机、标定与质量 | [2 · e33edc69](https://github.com/780308/fly2twin/tree/e33edc6921458e6222caee089e877d0b75a8b4c5) · [3 · f6e0a459](https://github.com/780308/fly2twin/tree/f6e0a459dc2c73344239a21c9e6f29b21f0f1f40) · [4 · 4466a025](https://github.com/780308/fly2twin/tree/4466a0255ed2ba3484ced01814605ab62a5d8757) |
| 九楼和跨场景实走 | [5 · 1f532573](https://github.com/780308/fly2twin/tree/1f532573a5f9e715f11f3945fc2ce9579604dee4) · [6 · ebbc9cd5](https://github.com/780308/fly2twin/tree/ebbc9cd524a10d85070cad6299d89f02420e1c75) · [7 · 87b720e2](https://github.com/780308/fly2twin/tree/87b720e28e2235173c60ae16ddd4fa3941ab6f54) |
| TUM 资产与路线 | [8 · 2be342d9](https://github.com/780308/fly2twin/tree/2be342d9a6422910815f97c75352b26640d04d73) · [9 · 32ac9c1d](https://github.com/780308/fly2twin/tree/32ac9c1d00e38e29b34181b1b08841bde21ad731) |
| 画质传递与冷复跑 | [10 · 82b6dcb1](https://github.com/780308/fly2twin/tree/82b6dcb19218682f646354706a77020aa35ca80d) · [11 · 90dca6b0](https://github.com/780308/fly2twin/tree/90dca6b0c90a36a6b319d96b71cdd58b6d258c01) · [12 · 55a545b5](https://github.com/780308/fly2twin/tree/55a545b54e3a56cea9b88915226819f26c8ac7fc) |
| 分层资产与机器人视角 | [13 · 96253e19](https://github.com/780308/fly2twin/tree/96253e19e67e546b28a339267404cdf42cbaf54a) · [14 · 5e3eab9b](https://github.com/780308/fly2twin/tree/5e3eab9b337a3b4ebe4b4d27c3299252bfa50620) |
| 采集、检索、位姿核验 | [15 · d42357cf](https://github.com/780308/fly2twin/tree/d42357cf70e4dfc0a5c2a70a0efee01affd8a80e) · [16 · 2a8aa851](https://github.com/780308/fly2twin/tree/2a8aa851de645dc465581ddaf7f63a4a444352de) · [17 · 115f9dd5](https://github.com/780308/fly2twin/tree/115f9dd5274e9210455f24e555228464864d9c18) |
| 独立展示 | [pages · 6b1c0835](https://github.com/780308/fly2twin/tree/6b1c0835aee176c3b57e8a7efd7b9ab7e8870ca5) |

示例用独立目录检出第九阶段，不在已有工作树内切换。

```bash
rev=32ac9c1d00e38e29b34181b1b08841bde21ad731
base=$(mktemp -d)
git worktree add --detach "$base/history" "$rev"
git -C "$base/history" rev-parse HEAD
git -C "$base/history" status --short --ignored
```

读完后确认没有新文件和进行中的作业，再用 `git worktree remove "$base/history"` 和 `rmdir "$base"`。仅恢复代码用提交即可。要跑带有固定相对路径的阶段，按[阶段索引](README.md#按阶段反查)找原工作树和服务器依赖。Git 备份、未提交内容与服务器资产需要分别保护。

[历史映射表](catalog/coverage.json)保留两份首页旧段落和学习旧入口。原先跨阶段的首页提要已并入本手册。教学原件保留自己的用途，例如 III 的标定反例、VI 的双链教程、XIII 的六章课程、XIV–XVII 的逐帧短文。协议、原报告、锁与旧版答题记录按各自时间解释。

## 后续科研问题

最值得继续问的是，同一个位置上，照片网格能否在没有查询真值时预告**沿哪个运动方向最容易估错**。困难路线 g010 的三个严重错误都有不足 1 px 的内点重投影中位数。可能是几何约束弱，也可能是错误对应彼此一致，或参考深度有偏。重启时先对照不同路线和参考图，验证方向预测是否胜过共视、内点数和纹理等廉价基线。若效果只来自 g010 或不跨路线，就停止泛化主张。详见[候选比较、反例和停止条件](RESEARCH.md#后续科研探究方向与高价值候选课题)。本次收尾未启动下一阶段。
