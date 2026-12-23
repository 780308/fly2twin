# Phase XIII · 从标定 RGB-D 到可检验的导航资产

[研究结论](../../study/phase13/README.md) · [工程接口](../../study/phase13/engineering.md) · [复跑](../../study/phase13/reproduce.md) · [离线查看页](../../study/phase13/replay/README.md)

图中实线表示本轮执行，虚线标出明确排除的操作或未验证推断。节点说明哪些部分沿用旧代码、哪些是自写适配和外部组件。三间房均从原始观测重新构建 A。fr1 复用原场景的划分与三点路线断言，完整高斯只在两间真实房间各训练一次。

## 1　先按时间隔离，单独签收照片网格

```mermaid
flowchart TD
  I["原始 RGB、深度、K、米制位姿与时钟"] --> F["关联及坐标审计"]
  F --> O["fr1 复用 XII 断言与工程地图协议"]
  F --> N["fr3 和 ICL 自写时间切分与轴向适配"]
  N --> T["只从构建段均取 362 组"]
  N --> M["构建侧全部深度 1919 或 1146"]
  N --> Q["留出与缓冲隔离，评价端另开"]
  O --> T
  O --> P["旧工程规则 1268 帧，含回归深度 12/20"]
  M --> G["复用严格栅格与投影复核"]
  P --> G
  T --> S["深度位姿，TSDF 和彩色点云"]
  S --> L["原布局选择，最多 102 张照片及 UV"]
  S --> K["截取车身高度内的障碍三角面"]
  G --> R["支撑、占障、未知、保守通行图"]
  R --> A["A 照片资产 USD"]
  K --> A
  L --> A
  A --> V["重开材质、碰撞、足迹、首张照片与路径清单"]
  X["屏蔽训练目录、源图和 gsplat"] -.->|"禁读"| A
```

[阶段图代码](../../scripts/phase13/pipeline.py)将 A 的父节点固定为 layout 与 navigation。fr1 初次接线与正式批独立建包。新场景若没有能连通的中心点就保留静态资产。本轮三场均有路线。fr1 的工程调查会检查旧开发观测，不能沿用新场景的独立性表述。 [逐阶段打开的文件](../../study/phase13/evidence/inputs.json)

## 2　把同一台相机交给不同表示

```mermaid
flowchart LR
  F["同一构建侧 362 组"] --> H["复用 H2 classic 50k 和完整 SH3"]
  F --> L["同一网格和布局"]
  L --> A["A 照片图集"]
  H --> B["B 训练位姿高斯图集"]
  L --> B
  A --> M["自写 USD 读取和 CPU 首交"]
  B --> M
  H --> C["本地 gsplat 回放"]
  H --> V["VR-Robo 修改后官方 RGB"]
  P["同一 K、光学 c2w、裁剪和时刻"] --> M
  P --> C
  P --> V
  M --> Z["RGB、首交 z、有效掩码"]
  C --> E["RGB、期望 z、alpha"]
  V --> W["仅 RGB，配对复算"]
  V -.->|"未用于控制"| U["视觉策略"]
```

运动机位由 CPU PhysX 120 Hz 的实载底盘乘固定外参取得，每四步一帧，三条路共用。主影片全程离线回放，另在 412、440 两个时刻等候 VR 的 GPU 回执再推进。图集制作走历史源图裁剪，成像比较统一 0.05–10 m。 [同一像素](../../study/phase13/learn/02_coordinates.md) · [VR-Robo L1–L3](../../study/phase13/vr/README.md)

## 3　同一批路径与碰撞层

```mermaid
flowchart TD
  G["已观测地面和低障三角面"] --> U["A 场景内实载 USD"]
  G --> D["自写换轴后调用官方 Habitat PathFinder"]
  D --> N["Recast 按足迹烘焙，原端点寻路"]
  Q["每场冻结 44 开发和 20 确认"] --> N
  Q --> S["指定直段"]
  Q --> P["栅格搜索可绕行"]
  S --> K["自写统一圆柱、支撑与净距检查"]
  P --> K
  U --> K
  N --> K
  K --> J["D 原提案与加查后双遍复测"]
  O["只在独立端读取 ICL 客厅 OBJ"] --> T["计算误放、误封与未知"]
  J --> T
  K --> T
  U --> R["原控制器和保守地图预检"]
  R --> B["三条已签收短路线，实际轮关节与接触"]
  R --> Z["四条额外 D 预检未过，积分零步"]
  N -.->|"无直接放行"| B
```

对 fr3 另用 Recast 原函数跟踪器定位见证面，并按路径 XY 投影对五个车身形状做静态扫掠。这两项事后分析没有改候选或安全门。另用官方 Habitat-GS 载入上游场景和自建 fr1 高斯 RGB-D。 [外部调用表](../../study/phase13/external.md) · [D 复测](../../study/phase13/physical/admission_replay.md) · [有向扫掠](../../study/phase13/physical/oriented.md)

## 4　检索、成像与实际机载分开评分

```mermaid
flowchart LR
  G["每臂渲染同一 96 个图库位姿"] --> R["匿名乱序 RGB"]
  Q["实拍查询 fr1 20，fr3 40 加 40"] --> R
  R --> D["独立 CPU 进程 AlexNet 和余弦排名"]
  D --> T["接回位姿，首位和前五"]
  K["固定 0.50 m 且 30 度"] --> T
  Q --> I["同位姿实拍对渲染"]
  I --> M["全图 PSNR、LPIPS 与测量处 z"]
  B["真实仿真刚体位姿"] --> V["机载覆盖、相邻变化、时序"]
  V -.->|"缺少同位实拍"| X["无机载真值画质或定位结论"]
```

训练图像的图库参照、VR 和实际三臂分别评分。缺帧留在全组，另列可匹配和共同有效集。ICL 仅作几何参照。 [检索与画质分母](../../study/phase13/visual/README.md) · [低机位实测](../../study/phase13/physical/exploration.md)

## 5　恢复与追溯

```mermaid
flowchart LR
  I["run 清单、原始输入摘要"] --> V["核对锁、PID 起点、容器、依赖和输出"]
  V -->|"全部一致"| R["复用并重开"]
  V -->|"版本变化或签收缺失"| X["verify 拒绝"]
  X --> Y["resume 隔离旧结果，重算受影响的阶段"]
  Y --> V
  H["训练中断 34700，完整快照 34500"] --> Y
  S["只改最差例数量 3 到 4"] --> A["仅 2 个 score 阶段重做"]
  A --> V
```

真实中断与故意中断副本分别记账。冷验证又换目录离线取得五份输入，重建 A，46 项文件独立相同。 [恢复演练](../../study/phase13/evidence/recovery.json) · [冷验证](../../study/phase13/evidence/cold.json) · [运行总账](../../study/phase13/runs.json)
