# 静态短段通行验证

Phase XIII 工作树基线 `55a545b54e3a56cea9b88915226819f26c8ac7fc`。本轮证据写入 `fly2twin_work/phase13_real2sim/physical/run_001`。首次预检磁盘可用 231 GiB。本模块预算为 5 CPU、5 GiB RAM，磁盘余量下限 50 GiB。只使用 CPU。Phase XII `run_003` 作为只读联调输入。本地 CPU Python 已复核 NumPy 1.26.4、SciPy 1.15.3、Matplotlib 3.11.2。Phase XII 已验证路线作为正常对照，预计短段实测能同时出现通行、占障和未知三种结果。若短段缺少其中一种，仍保留全部冻结样本和实际分母。

预注册用半径 0.134 m、高度 0.19125 m 的圆柱包络，最大坡度 15°、最大台阶 0.02 m。地图为 0.05 m 原始格，至少三个实测地面观测，插值地面不计支撑。种子 13，正负 X/Y 四方向各延伸 0.4 m，反向同一几何段只保留一次。三档按中心线与原始占障格闭方形的最近距离抽样，另外抽取扫掠物理足迹碰到未知、缺地面观测或越界的段。每档至多 16 条，抽取顺序每三条中的最后一条留确认。

固定短段通行、加余量 0.12071067811865475 m 的通行、两端连通性、原始 USD 实载碰撞三角形静态扫掠分别记录。候选提出的路径交同一个检查器重算。预测证据不足为 `UNKNOWN`，实测非支撑碰撞有优先权。参考缺失时真实通行标 `UNKNOWN`。ICL 参考为独立的合成场景表面，评测进程只读参考几何以及已冻结的查询，使用构建侧记录的坐标系。

ICL 在读取 OBJ 前登记交叉校验。在构建轨迹的首、中、末三帧按固定像素网格发射射线，比对同像素 PNG 光轴深度。每帧至少比较到 80% 的有效像素，绝对误差 P50 不超过 0.04 m、P90 不超过 0.15 m。射线使用构建侧原始导出的相机与变换。参考 OBJ 中选择名义 z=0 的 ±0.10 m 区间、倾角 ≤15° 内的最大三角面，取同面三角形作为参考地面。地面定义与测得 z 范围共同登记。检验失败则参考真值记未知。发布资料证实场景有 OBJ 表面真值和 POV-Ray 到相机的左右手换轴，文件实际轴向由射线比对核验。 [ICL-NUIM Living Room](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html) [Handa 等，ICRA 2014](https://www.thomaswhelan.ie/Handa14icra.pdf)

地图查询对格子按闭方形计算与中心线的距离。物理足迹检查所有相交格子的地面观测、坡和相邻面高差。加余量继续检查物理足迹的支撑，并扩大占障与未知范围的查询半径。连通性在已知可通行格上作四邻域搜索，找到路径后重新扫掠。`NO_KNOWN_PATH` 表示在该观测格图未得到候选路径。USD 从组成场景重读全部启用的静态三角面碰撞体，归档所用层与世界矩阵。碰撞扫掠将障碍三角面裁剪到机器人垂直包络，再对扫掠中心线求水平最近距离。支撑并集边界检查全足迹，场地高程采样间距至多 12.5 mm。相邻采样点高度变化导致的接触区间存在歧义时保留 `UNKNOWN`。Habitat 的返回路径按原样投影到支持表面，另外加入原请求端点之间的短桥接段后复查。路径记录包含三维吸附偏移、原始和桥接水平路径长度、两种扫掠结果。

## FR1 开发结果

FR1 `run_001` 冻结 64 条，同四档各 11 条开发、5 条确认。冻结 SHA-256 为 `324a170637eb7568a70b4cea3d353269b461a9658976a8143882d9392d2f0720`。开发 44 条的最终运行证据在 `/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/physical/run_001/fr1_dev_final`。

| 检查 | 通过 | 受阻 | 未知 | 总数 |
| --- | ---: | ---: | ---: | ---: |
| 地图固定短段，物理足迹 | 3 | 21 | 20 | 44 |
| 实载 USD 固定短段，物理足迹 | 7 | 20 | 17 | 44 |
| 地图固定短段，带余量 | 0 | 30 | 14 | 44 |
| 实载 USD 固定短段，带余量 | 4 | 28 | 12 | 44 |
| 地图提出路径的共同 USD 检查，物理足迹 | 3 | 0 | 0 | 3 |
| Habitat 提出路径的共同 USD 检查，含原端点桥接，物理足迹 | 7 | 0 | 2 | 9 |
| Habitat 提出路径的共同 USD 检查，含原端点桥接，带余量 | 4 | 3 | 2 | 9 |

物理足迹下地图识别 20 组端点受阻、21 组端点未知、3 组有路径。Habitat 报 9 组可达、35 组无路径。双方都有路径的 `s2-02`、`s2-08`、`s2-13` 长度均约 0.400000 m。FR1 缺独立参考，已知受阻和已知可通行的分母均为 0，44 例参考均未知。地图预测未知为 20/44，带余量为 14/44。冻结查询中，第一档 11/11、第二档 8/11、第三档 11/11、第四档 11/11 的开发候选足迹碰到观测未知、缺支撑或越界。

[四个代表性开发查询](fr1_dev_paths.png)。`s1-05` 从 (-1.675, -2.525) m 到 (-1.675, -2.125) m，地图中心线进入占障格。USD 体高内最近障碍相距 0.222418 m，最近支撑边界为 0.225 m。USD 放行物理足迹，带余量受阻。Habitat 提出 0.4 m 路径，带原端点复查的结果一致。`s2-01` 地图因缺观测拒判，实载三角面距中心线 0.05009 m，物理足迹受阻。`s2-08` 地图和 USD 的物理足迹检查都通过。`s3-11` Habitat 提出路径，USD 最小支撑边界距离 0.127475 m，物理足迹支撑未知。四例均属于冻结开发集。另在旧三点路线做额外正常对照，地图和 USD 两层在物理足迹及带余量检查均通过。该对照不计入冻结样本分母。

## 启动、实测成本和恢复

在研究树根运行。`site` 只有 Shapely 2.1.2，安装在本次独立运行目录。USD 使用 Phase XII 已存档的 CPU Python 绑定。Open3D 0.19.0 已存在于 CPU Python 依赖中。

```bash
base=../fly2twin_work/phase13_real2sim
physical=$base/physical/run_001
py=../s20_work/method_baselines/environments/pgsr_r0/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=2
export PYTHONPATH="$PWD/$physical/site:$PWD/../fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python"

"$py" -B -m scripts.phase13.physical freeze --run "$base/fr1/run_001"

strace -f -qq -e trace=openat,openat2 -o "$physical/fr1_dev_replay.opens.log" \
  "$py" -B -m scripts.phase13.physical evaluate --run "$base/fr1/run_001" \
  --out "$physical/fr1_dev_replay" --split dev \
  --external "$base/habitat/run_001/tum_dev/paths.json" \
  --normal-route "$base/fr1/run_001/navigation/route.json"

"$py" -B -m scripts.phase13.physical plot --run "$base/fr1/run_001" \
  --evidence "$physical/fr1_dev_replay/paths.json" --out "$physical/fr1_dev_replay/paths.png" \
  --case s1-05 --case s2-01 --case s2-08 --case s3-11
```

| 运行 | 壁钟 | 峰值 RSS | 实际退出 | 证据与恢复 |
| --- | ---: | ---: | ---: | --- |
| Phase XII 只读地图联调冻结 | 0.32 s | 80,084 KiB | 0 | `probe_fr1/queries/paths.json`，共 64 条 |
| Shapely 隔离安装 | 21.81 s | 66,908 KiB | 0 | `site`，固定版本 2.1.2 |
| FR1 初版开发评测 | 18.82 s | 199,824 KiB | 0 | `fr1_dev`。几何检查发现精度网格重采样使两片共享面的角点产生了约 0.1 μm 裂缝。`s2-02` 本来相距 0.190394 m 的支撑边界被错误报为 0.035355 m。保留初版，撤掉精度重采样后重读原三角面。 |
| FR1 修正后开发重读 | 18.70 s | 200,012 KiB | 0 | `fr1_dev_reread`。四条 USD 由未知变通过，地图和冻结文件摘要均相同。 |
| FR1 最终开发评测及文件访问追踪 | 19.36 s | 192,692 KiB | 0 | `fr1_dev_final` 和 `fr1_dev_final.opens.log`，与修正后开发重读统计一致；打开 USD 组成层，未打开独立 OBJ。 |
| FR1 四例图 | 0.96 s | 129,056 KiB | 0 | `fr1_dev_paths.png` |
| 参考交叉核对联调 | 见探针日志 | 见探针日志 | 0、2 | `reference_probe_001`。正确变换得到一例通过、一例受阻。故意平移 0.35 m 的变换触发失败，两例真实状态未知。探针开始时 OBJ 小数文本 `.51` 被 Open3D 的 OBJ 读取器拒绝，恢复时把同一数值写作 `0.51`。 |

冻结入口接受内容完全一致的重复执行。评测每次使用新输出目录，旧结果、旧失败和日志都可回读。确认使用独立的 `--split confirm` 参数和新输出目录，等待方案锁定后再执行。

## 三场景开发证据

[汇总证据表](dev_summary.csv)记录绝对计数和三个分母。[FR1 逐条 CSV](fr1_dev_paths.csv)、[FR3 逐条 CSV](fr3_dev_paths.csv)和 [ICL 逐条 CSV](icl_dev_paths.csv)各有 44 条冻结开发查询。最近障碍距离按中心线报告，ICL 的上下界来自有坡地面上扫掠高度区间的交与并。空值表示未执行该测量、未提供候选、该搜索半径内无障碍，具体可从同列判定和服务器完整 JSON 核对。固定真值可通行的 FR1/FR3 分母均为零。FR1 `run_002` 的冻结清单、观测地图和实载碰撞层与 `run_001` 的对应文件逐字节一致，静态统计沿用 `run_001`。

| 场景 | 地图固定短段，通过/受阻/未知 | 实载 USD 固定短段，通过/受阻/未知 | OBJ 固定短段，通过/受阻/未知 | D 原端点提出路径/全体 | D 原端点路径复查，通过/受阻/未知 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FR1 开发 | 3/21/20 | 7/20/17 | 0/0/44 | 9/44 | USD 7/0/2 |
| FR3 开发 | 0/22/22 | 12/18/14 | 0/0/44 | 16/44 | USD 12/2/2 |
| ICL 开发 | 3/21/20 | 7/19/18 | 14/30/0 | 6/44 | USD 6/0/0，OBJ 6/0/0 |

表内为物理足迹结果。[FR3 案例图](fr3_dev_paths.png)显示 D 路径 `s4-04` 和 `s4-13` 在共同检查下受阻。原端点桥接前后检查一致。这里采用半径 134 mm 的圆柱包络。另见[实载车体扫掠](oriented.md)。两例路径与实载低障中心线距离分别为 0.070711 m 和 0.087887 m。FR3 的 D 导航网格与 USD 检查来自同一个候选碰撞层。FR3 图上的固定段和 D 建议的曲线分别检查。

[ICL 案例图](icl_dev_paths.png)显示固定短段、绕行和独立参考净距。地图固定短段假通为 0/30、假封为 2/14、拒判为 20/44。带余量时分别为 0/41、1/3 和 12/44。两条体检假封样本 `s1-07`、`s1-10` 重叠，中心线距参考最近障碍同为 0.134354 m，超过物理半径仅 0.354 mm。D 固定短段放行 5/44，独立参考已知受阻中的放行数为 0/30，已知可通行中的未放行数为 9/14。D 提出的六条路径在两套几何的共同体检中均通过，带余量复查均受阻。`s2-08` 固定短段在两套几何中均受阻，地图另外找到 0.500 m 的路径，D 另外找到 0.432994 m 的路径，回接原端点后的平面长度是 0.436348 m。D 的这条绕行在两套几何的物理足迹检查中均通过。

## ICL 发布几何的坐标复核

首读的 OBJ 工具跳过了多边形面，读回 19,200 个原始三角形，丢失房间地面等四边形。记录在 `icl_reference_dev.log` 与 `icl_reference_dev_triangulated.log`。完整读取 24,718 个顶点和 48,814 个三角形，包含 `room_floor` 的 5 个发布版四边形生成的 10 个三角形。解析器保存换投影的 10 个面、源顶点扇形剖分的 3 个非简单四边形和 8 个零面积面。完整几何按同轴假设投影时覆盖到 100%，三帧 P90 误差仍分别为 0.549、1.748 和 0.269 m，该版实际退出 2，结果在 `icl_reference_dev_full_faces_reread.json`。

独立下载同一场景的官方 POV-Ray 源。对照发布版 `living-room.obj` 和 `living_room_POV_geom.inc` 中六组同名几何，验证 X 反射 `diag(-1, 1, 1, 1)`、Y/Z 保持、平移为 0。六组反射后的双向最近顶点最大差 ≤0.53 μm。场景构建侧坐标 `world_from_global` 左乘这一明确的文件坐标转换。变换的核验记录在 `official_pov_001/obj_to_pov_x_reflection.json`，输入矩阵见 [ICL OBJ 坐标规范](icl_obj_basis.json)。 [ICL-NUIM Living Room](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html)

| 构建侧深度帧 | 有效比对点 | 光轴深度误差 P50 | 光轴深度误差 P90 |
| --- | ---: | ---: | ---: |
| `depth/1.png` | 768/768 | 3.71 mm | 14.23 mm |
| `depth/753.png` | 768/768 | 2.22 mm | 7.93 mm |
| `depth/1508.png` | 768/768 | 2.44 mm | 13.13 mm |

参考支持面公有平面归类为 52 个三角形，投影面积 29.584 m²，支撑高程在构建世界坐标下为 -12.22 至 19.02 mm，倾角 0.2613°。`icl_reference_dev_published_basis.opens.log` 记载独立过程打开了原 OBJ、冻结查询、构建相机和三张构建深度。`icl_dev_d.opens.log` 记载候选评估读取了小型真值 JSON 和组成 USD，未读原 OBJ。

| 补充运行 | 壁钟 | 峰值 RSS | 实际退出 | 服务器证据 |
| --- | ---: | ---: | ---: | --- |
| FR3 固定段开发 | 4.77 s | 242,500 KiB | 0 | `fr3_dev` |
| FR3 加 D 共同检查 | 32.92 s | 244,696 KiB | 0 | `fr3_dev_d` |
| ICL 全面读取，同轴假设 | 2.60 s | 336,188 KiB | 2 | `icl_reference_dev_full_faces_reread.json` |
| ICL 独立参考，发布坐标换轴 | 96.01 s | 357,524 KiB | 0 | `icl_reference_dev_published_basis.json` |
| ICL 加 D 共同检查 | 9.15 s | 164,960 KiB | 0 | `icl_dev_d` |
| ICL 独立 D 建议路径复查 | 34.45 s | 105,068 KiB | 0 | `icl_reference_d_dev.json` |

```bash
run=$base/icl/run_001
fields=study/phase13/physical
obj=$base/icl/reference_001/raw/living-room.obj
external=$base/habitat/run_001/icl_dev/paths.json

"$py" -B -m scripts.phase13.physical reference --queries "$run/queries/paths.json" \
  --obj "$obj" --transform "$run/survey/world.json" --obj-basis "$fields/icl_obj_basis.json" \
  --calibration-run "$run" --out "$physical/icl_reference_dev_replay.json" --split dev

"$py" -B -m scripts.phase13.physical evaluate --run "$run" --out "$physical/icl_dev_replay" \
  --split dev --external "$external" --reference-evidence "$physical/icl_reference_dev_replay.json"

"$py" -B -m scripts.phase13.physical.reference_paths --queries "$run/queries/paths.json" \
  --external "$external" --calibrated "$physical/icl_reference_dev_replay.json" \
  --obj "$obj" --transform "$run/survey/world.json" --obj-basis "$fields/icl_obj_basis.json" \
  --out "$physical/icl_reference_d_dev_replay.json" --split dev

"$py" -B -m scripts.phase13.physical.tables --evidence "$physical/icl_dev_replay/paths.json" \
  --reference-paths "$physical/icl_reference_d_dev_replay.json" --out "$physical/icl_dev_replay.csv"
```
