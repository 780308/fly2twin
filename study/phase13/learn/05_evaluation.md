# 05　看懂分母，再决定能不能走

**先做这一题**　给机器人 44 段各 40 cm 的直线，地图没有把任何已知受阻段判成可通行。能否回答“可以放心开”？看 [ICL 开发逐段表](../evidence/icl_first.json)，用下面这条命令先数三组样本。只需 Python 3.10+，不加载 OBJ 或训练模型。

```bash
python3 -m scripts.phase13.lesson safety
```

在 `icl/run_001` 生成的资产上，独立端 `physical/run_001/icl_dev` 给出的答案如下。行是独立合成场景表面的判定，列是只读构建侧 RGB-D 生成的地图。机器人半径 134 mm、高 191.25 mm，表中不加规划余量。

| 真实几何 ∖ 地图 | 通行 | 受阻 | 未知 | 合计 |
|---|---:|---:|---:|---:|
| 受阻 | 0 | 19 | 11 | 30 |
| 通行 | 3 | 2 | 9 | 14 |
| 未知 | 0 | 0 | 0 | 0 |
| 合计 | 3 | 21 | 20 | 44 |

- 误放率用第一行。0/30，说明 30 段中有 19 段被正确挡下，另 11 段拒判。样本不大、部分相邻，不能把观察到的零当成零风险。
- 误封率用第二行，2/14 约 14.3%。`s1-07`、`s1-10` 重叠，真值与外形半径只差约 0.35 mm，远小于 50 mm 网格。应同时看净距，不能把两段当成两个独立的新问题。
- 预测未知 20/44，约 45.5%。机器人只能把未知留待补测。若一律停车，实际允许通过的已知可通行段只有 3/14。若真实场景没有独立参考，误放与误封的分母均为零，写“未定义”。

```mermaid
flowchart LR
  A[冻结起终点与足迹] --> B[构建地图的直线扫掠]
  A --> C[实载 USD 三角面扫掠]
  A --> D[仅评测进程读独立 OBJ]
  B --> E[按路径 ID 连接]
  C --> E
  D --> E
  E --> F[混淆表与拒判比例]
```

**如何读一行**　`rows` 数组长度 44，按 `id` 连接 `cases` 中的详细记录。`grid_body`、`loaded_collision_body` 与 `reference_body` 分别回答离散地图、实际碰撞体与独立参考上的直线问题。`grid_path_body` 允许换路。`with_margin` 多扣 120.7107 mm 的安全余量，需同时更换比较两侧的条件。算法见 [冻结与独立求交的说明](../physical/README.md)、[grid.py](../../../scripts/phase13/physical/grid.py) 与 [evaluate.py](../../../scripts/phase13/physical/evaluate.py)。原始成像方法见 [Handa 等，ICRA 2014](https://www.thomaswhelan.ie/Handa14icra.pdf) 和[官方场景](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html)。

**自测**　若把 20 个未知全部记成“判阻”，误封率会是多少？答为 (2+9)/14 = 78.6%。这衡量把未知变成停车命令的行为。原始表示的误封和拒判应保留两项。

[下一页从一条路查错](06_case_study.md) · [学习目录](README.md)

## 为什么 10/40 和 10/14 都要报

[fr3 开发逐例](../visual/fr3_dev.csv) 有 5 种图库，各 40 个真实相机查询。photo 来自 96 张构建照片，A 与 B 是同一网格的两张不同图集，C 与 VR 来自同一个高斯文件。给检索进程的是独立打乱后的 N×480×640×3 个 8 位数。AlexNet 的 256×6×6 特征拉直成 9,216 维单位向量，内积大的排在前面。位姿只在排序完成后参与评分。看 [blind.py](../../../scripts/phase13/blind.py) 的 Extractor 与 rank，再看 [evaluation.py](../../../scripts/phase13/evaluation.py) 的 errors 与 join。感知距离采用 [Zhang 等，CVPR 2018](https://richzhang.github.io/PerceptualSimilarity/) 提出的特征比较思路，LPIPS 的 AlexNet 标定与检索特征的余弦分数作用不同。

若候选相机中心相距 ≤0.50 m 且旋转差 ≤30°，它才算合格。dev_029 只有一个合格参考 g030，距离 0.445 m，角差 28.06°。A 首推 g033，角差只有 12.09°，却相距 0.685 m。第二名才是 g030。B、C 和 VR 均把 g030 排在首位。查看 first_five 和 eligible_count 两列即可区分排序错误与没有候选。

```bash
python3 - <<'PY'
import csv
a = [r for r in csv.DictReader(open('study/phase13/visual/fr3_dev.csv')) if r['arm']=='A']
m = [r for r in a if r['matchable']=='True']
print(len(a), len(m), sum(r['top1']=='True' for r in m), sum(r['top5']=='True' for r in a))
PY
```

预期为 40、14、10、14。26 个相机没有同时合格的参考。只报 10/14 会高估可提供的服务，只报 10/40 又难以判断检索器能否从现有候选里选对。在 [fr1 开发逐例](../visual/fr1_dev.csv) 上，A/B/C 各 20/20。三个图库各 96 张的自查询均全部找回，打乱位姿标签后首位只中 2/20。这个旧场景对首位率已经失去区分能力。

## 不依赖已算好的命中标签

```bash
python3 -m scripts.phase13.lesson retrieval
```

这条练习只用 Python 标准库。打开[冻结的 96 个图库相机](../visual/cameras_fr3_gallery.json)和[40 个开发相机](../visual/cameras_fr3_dev.json)，取 4×4 的 `c2w`。平移误差为两列平移向量的欧氏距离，转角为 `acos((tr(Rqᵀ Rg)−1)/2)`，对反余弦的输入先裁剪到 [−1,1]。把每个查询的合格集合与 CSV 前一位和前五位相交，最后与原标签逐项核对。[练习实现](../../../scripts/phase13/lesson.py) 中 `pose_errors` 和 `retrieval` 是完整步骤。这里复查位姿和分母，完整特征复算另需原始图像和权重。

预期 A 首位开发 10/40，合格子集 10/14。锁定后的确认组 40 张都能找到合格参考，A/B/C 各 34、35、37 次。以 A 的 `confirm_024` 为例，首选 g009 离相机 0.50534 m，C 的 g008 离相机 0.41325 m 左右。前者比门限多 5 mm 就记失败。可以重读[同机位图](../images/fr3_confirm.jpg)，看看清晰度更高是否足够解释两条路径的排序。

**检索自测**　fr3 开发组 C 打乱标签后前五也有 14/40，是否说明标签泄漏？单个置换不足以下此结论。检查 [seed 13 对照表](../visual/control.json)，`g031` 在相邻查询里反复出现，碰巧被赋给 `g030` 即可一次命中 11 张。额外 2 万次全库置换的前五平均命中 1.55 张。要核对传入检索器的像素和参数，还要考虑相邻帧共享信息。[详细比较](../visual/README.md)

**与机载相机的关系**　[第 2 章](02_coordinates.md) 的 tick 412 只有模拟视角，没有同位置实拍。给它计算实拍 PSNR 或把它当第 21 张查询都会改变任务。对车辆转向会出现的跳变，去[逐时刻表](../visual/motion.csv)找 tick 1124。相邻帧 MAE 的峰值也会受运动速度影响。
