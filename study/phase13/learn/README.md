# 从一束光线学会检查 Real2Sim

**六章已完成。** 2026-12-23 更新。第 2 章到第 4 章都能回到同一台车的第 412 个物理时刻。最后两章加入检索置乱、独立几何、有向车体和低位视点的反例。正文包含本轮实测，原论文结论、未执行的策略实验和下一轮假设各自标记。[研究页](../README.md) · [离线练习](../replay/README.md) · [脚本版本快照](https://github.com/780308/fly2twin/tree/93394c9822a8a63193a93afe05e28a52c8cc523b/scripts/phase13)

| 阅读顺序 | 本轮实验编号 | 读完试着回答 |
|---|---|---|
| [01　从 RGB-D 到短距轮驱](01_pipeline.md) | `fr1/run_001`、`run_002` | 看起来是地面的地方，需要什么证据才能把车放上去？ |
| [02　同一个点在两台相机里](02_coordinates.md) | `fr1/run_001` 第 412 步，`run_002` 三臂 | 同一个世界点为何有 2.491 m 与 3.725 m 两个光轴深度？ |
| [03　VR-Robo 的高斯相机](03_vr_robo.md) | `vr/preflight_001`、`fr1_001`、`fr1_sync_001`、`fr3_001` | 改机位、改主点和转动车体时，红点各往哪里走？ |
| [04　Habitat-GS 通行表示](04_habitat_gs.md) | `habitat/run_001`、`diagnostic_001` | 怎样打开官方场景，在同一批端点查长度、吸附和直达？ |
| [05　自己数一遍分母](05_evaluation.md) | `physical/run_001`、`ops/vr_scores_001`、`shuffle_001` | 为什么 12/40 与 12/14 都对？拒判能否记为判阻？ |
| [06　复现一条分歧](06_case_study.md) | `physical/admission_001`、`fr3/ray_case_001`、`physical/oriented_001`、`wheel_002` | 为何圆形足迹与障碍相交，车沿指定方向却可能有空隙？ |

## 15 分钟速览

前 4 分钟打开[轮驱对照片](../media/fr1_onboard.mp4)，停在 **3.433 s**。先看桌沿、地面和黑洞，再看黄色路径上的实际位置。把第 1 章靠近手持机位的照片网格与低位相机对照。随后 5 分钟按第 2 章计算下面的一点。最后 6 分钟在[离线查看页](../replay/index.html)选「实拍检索 → 仅 A 未中、C 首位命中」，比较 `confirm_007` 与 `confirm_024`，再切到「路径争议 → 低障与停车朝向」。

在本分支仓库根执行，仅需 Python 3.10+ 标准库和随 Git 保存的小表。

```bash
python3 -B -m scripts.phase13.lesson pixel
```

应从深度原数 12455 得到世界点约 (0.24803, 2.55633, 0.19638) m，再投到 (322.734, 237.681)。车载光轴 z 为 3.72494 m。把它和重开网格的 3.73097 m 对比，先解释约 6 mm 的不同，再研究高斯约 0.735 m 为何需要单独复查。

## 2 小时动手

| 时间 | 动手项 | 检查答案 |
|---|---|---|
| 0–15 分钟 | 第 1 章，画 RGB、深度和车体接触的三条路径，运行 `lesson photo` | 历史相同 9/9，禁读 0，2,408 个物理状态 |
| 15–40 分钟 | 第 2 章，用纸笔和 `lesson pixel` 分别算一次，刻意把矩阵用反 | 齐次坐标要先移到世界，再左乘新相机逆变换 |
| 40–60 分钟 | 第 3 章，改相机中心 15 mm。用章节中的 CPU 探针或本轮七帧图 | 计算的横坐标约 37.69。只改主点的预期是右 12、上 9 像素 |
| 60–80 分钟 | 第 4 章，按服务器命令重开 scene64。无环境则核对随库 [三次查询](../habitat/scene64_verification.json) | 两次可达，抬高 10 m 的目标不可达；复位画面应一致 |
| 80–100 分钟 | 第 5 章，用两行候选算 `dev_029` 的两个容差，再用 `lesson retrieval` 与 `lesson safety` 聚合 | A 整体 10/40、可匹配 10/14，ICL 直段误封 2/14，未知 20/44 |
| 100–120 分钟 | 第 6 章，运行 `lesson conflict`，写出额外假定停车转向前后两个答案 | 静态射线 z 0.4407 m，基本圆柱侵入约 46.11 mm，行驶方向的有向车体仍有约 49.5 mm |

短命令均在仓库根将 `lesson` 写全为 `python3 -B -m scripts.phase13.lesson`。以下四个练习也只读随库数据。

```bash
python3 -B -m scripts.phase13.lesson photo
python3 -B -m scripts.phase13.lesson retrieval
python3 -B -m scripts.phase13.lesson safety
python3 -B -m scripts.phase13.lesson conflict
```

## 术语索引

| 术语 | 查读位置 | 含义 |
|---|---|---|
| TSDF、UV、图集 | [01](01_pipeline.md) | 截断有符号距离用于融合表面，UV 决定三角面如何从图集中取色 |
| c2w、xyzw、像素中心 | [02](02_coordinates.md) | 相机到世界、四元数分量顺序、像素坐标约定 |
| SH3、alpha、期望 z | [03](03_vr_robo.md) | 三阶球谐表达视角相关颜色，透明度和透射权重参与深度聚合 |
| NavMesh、吸附、足迹 | [04](04_habitat_gs.md) | 可走多边形、端点移到可走区域、车体在地面占据的范围 |
| Top-1、Top-5、LPIPS | [05](05_evaluation.md) | 前一名或前五名是否至少有一个合格；感知距离越小越接近参考 |
| 误放、误封、未知 | [05](05_evaluation.md) | 参考受阻中错误放行、参考可通中错误封闭、预测证据不足 |
| 首交、支撑、保护停车 | [06](06_case_study.md) | 射线第一处交点、足下有无已观测地面、运行中触发安全制动 |

继续看[补充项目短卡](../external.md)、[下一步如何证伪](../research.md)或[服务器完整复跑](../reproduce.md)。
