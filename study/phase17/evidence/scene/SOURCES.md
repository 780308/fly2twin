# 场景来源和机位清单说明

主确认使用 ruslans3d 的 Van Gogh Room 合成纹理模型。第 15 阶段仅将它记为备用。实际使用的 GLB 来自 Habitat 测试包固定版本 `910c783fb954da8497ea5f811b843a76590ddddc`，21,835,724 字节，发行与本地 SHA-256 一致。原作者模型标注 CC BY 4.0。本实验按 Habitat 发行包的 CC BY-NC 4.0 在服务器处理模型与像素。另一候选 `apartment_1.glb` 实际取得 50,006,356 字节并核对 SHA-256。发行卡写 `apartment_0`，文件名为 `apartment_1`，沿用第 15 阶段对该身份差异的处理。两条尝试均未访问定位结果。[Habitat 固定资产](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes/resolve/910c783fb954da8497ea5f811b843a76590ddddc/van-gogh-room.glb) · [发行许可](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes) · [原模型与作者](https://sketchfab.com/3d-models/van-gogh-room-311d052a9f034ba8bce55a1a8296b6f9) · [Habitat 归属声明](https://github.com/facebookresearch/habitat-sim#license)

## 建图和图库

Van Gogh Room 的 15 个网格部件均有嵌入纹理。沿用模型 1:1 米制、Z 朝上和世界 Z=0 地板参考，源地板落在 −3.83 至 −1.89 mm。可容纳 0.2547 m 静态保护足迹的 5 cm 栅格最大连通域为 4.0225 m²。建图从 W 的 181 个空间位置各取两种朝向，按 M90 冻结 90 张低位和 272 张高位。保留两个合法但 0.5–6 m 深度范围内全空的站点。

362 个采集站只向 TSDF 提交建图 RGB-D 和标定位姿。与第 15 阶段共用 2.5 cm TSDF 体素、8 cm 截断和训练照片投影规则。其中 360 帧具有区间内有效深度。导出的 A 含 285,211 个三角面和一张 4096² 原照片图集，共 102 个纹理槽。USD 重新打开后逐项对齐原网格、面、UV、图集、纹理槽和首图。再从重开的 A 生成全部 96 张低位图库的原始 RGB 和光轴 z，96 张都有命中。采用非查询图库机位做 64 次独立双精度 W 首交比较，最大光轴误差 1.366 µm，八机位 A 像素与原图库逐元素相等。[设计及资产摘要](design.json)

困难路线使用第 16 阶段 `regAlex11_001` 回执所指 ICL Living Room 原 M90 资产、96 张图库及相机清单，均逐项核对摘要。建图、图库与之前 ICL 查询作为只读参考。

## 机位隔离与分层

候选线路由足迹、相机近锥、光轴姿态、到现存参考的几何距离和预置种子 17017 决定。新房建图另避开查询中心线周围 16 cm 的基座带。两批四段各十个低位视图，比较本批内部及与其余分区的 5 cm 且 5° 近重复。相机沿用 640×480、整数像素中心、420 px、右下前 c2w、0.18 m/1.40 m 标高与 0.055 m 前偏。朝向差 ≤30° 定义同朝向参考。最相近同向参考距离按 0.25 m、0.50 m 划分。两场景图库的八朝向密度使无同朝向参考这一层为空。

| 批次 | ≤0.25 m | >0.25 至 0.50 m | >0.50 m | 无同向 | 最小中心线间距 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Van Gogh Room | 8 | 22 | 10 | 0 | 0.155 m |
| ICL 新路线 | 10 | 6 | 24 | 0 | 0.672 m |

Van Gogh Room 段长度 0.63 至 0.81 m，四段朝向 281°、326°、191°、236°。最靠近的两段相差 45°。ICL 首轮因相邻机位小于等于 5 cm 联合角度门失败，保留失败回执。第二个纯几何设计通过联合近重复判定，但中心线有交叉，保留在 `design_crossing_002`。正式选样在纯几何阶段改为优先隔开 ICL 的静态保护足迹，最小中心线间距 0.672 m。旧大厅两批最近同向距离中位数 0.293 m、0.147 m。逐段重叠是 W 稀疏首交进入相应参考视锥且参考能看到同一点的比例。几何准入用于离线相机采集。[候选和分层摘要](design.json)

## 复现与审计

`$R17/scene` 存数据，`$R17/scene/inputs.json` 给出资产、图库与两个独立入口。真值文件位于 `$R17/scene/truth`。查询的资产感知链路仅使用各自发布目录中的 RGB。两批确认机位的 SHA-256 由主协议确认锁绑定。有效发放子进程用 bubblewrap 精确挂载本批 W、确认锁和机位文件，并审计成功打开文件。最初的负控因缺失锁文件退出非零，没有创建发布目录。后续只调用授权检查，格式错误、未知提交和锁前提交均被拒绝。建图、图库、三个历史 A/W 批次的实际命令、环境、开始结束、退出码和 CPU 计时见 `$R17/scene/logs`。

```bash
P=/home/dongxianghong/projects
R17="$P/fly2twin_work/phase17_pose_verification"
C="$P/s20_work/method_baselines/environments/pgsr_r0/bin/python"
export PYTHONPATH="$P/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=''
"$C" -B -m scripts.phase17.scene.calibration --root "$R17/scene"
"$C" -B -m scripts.phase17.scene --root "$R17/scene" snapshot
```

A/W 使用真值 c2w 重开 A 的完整首交，对照同位 W RGB 和光轴 z。Q5/Q20 分母为 W 有效像素，A 缺失按失败计。颜色 MAE 用 A、W 同时命中的 RGB8 通道。这里同时保存分帧算术均值和独立的总像素比率。历史大厅两批分别使用已有真实深度或以原 W 重渲染并对 RGB 字节解码结果逐像素核对。旧 ICL 沿用先前封存的真实 RGB 与 z。三个已见批次共 120 帧。逐帧诊断位于与场景盲输入分离的 `$R17/scene/diagnostics`。

| 批次 | W 有效像素 | Q5 | Q20 | A/W 同时命中 | A >10 m 像素 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 大厅旧 dev | 12,287,712 | 83.91% | 85.31% | 86.56% | 2,132,424 |
| 大厅旧 confirm | 12,287,710 | 83.68% | 85.13% | 86.38% | 2,129,169 |
| ICL 旧 confirm | 12,202,120 | 91.90% | 92.74% | 94.32% | 0 |

[大厅 dev](hall_dev.json) · [大厅 confirm](hall_confirm.json) · [ICL 旧确认](icl_old.json)
