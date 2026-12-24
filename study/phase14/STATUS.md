# 第十四阶段运行记录

服务器项目根 `/home/dongxianghong/projects`，研究工作树 `fly2twin_phase14_20261224`，运行根 `W=fly2twin_work/phase14_robot_view`。分支 `research/phase14-robot-view-real2sim-2026-12-24` 从远端第十三阶段 `96253e19e67e546b28a339267404cdf42cbaf54a` 建立。启动日为上海 2026-12-24。原目录 `fly2twin` 下更新中的指令、计划、配置及未提交改动原样保留。任务书 SHA-256 为 `e8a398f3ffd6303b3f97f9bdaa8d00d544cc5175d74a1734e7c799beebe244e3`。

按原目录角色表分派，决策 `gpt-6.3-astra xhigh`、传感器、检索、物理实施 `gpt-6.2-sol xhigh`；独立复核按该表用 `gpt-6.2-astra xhigh`。旧分支内配置不覆盖。调度、冻结、评测与结论由主代理汇总。保留原协议、断言及历史运行。

## 预检与校准

运行目录下 `ops/<编号>` 的 `pid/start/end/exit`、`command.sh/log/time` 为作业记录，首项另用 `system.sh/host.log/refs.txt`。恢复先查 `W/STATUS.md`、进程、GPU 锁与磁盘。

- `preflight_001` 取得四条远端分支基线。核实 server.json、容器、本地 VR-Robo 与 ICL 的对象、材质和发布包。无克隆。
- `regression_001/002` 的旧分数与候选见 [历史复算](evidence/baseline.json)。fr3 的车载九帧分别有 0、4、9 个机位满足三维距离、XY 距离、旋转单项，两种距离各自合取旋转均为 0。无车载实拍定位得分。
- `drive_001` 同一受保护路线真实执行一次，[重读记录](evidence/drive.json)。真值位姿闭环，视觉为离线请求。`pilot_sensor_001` 专用高低小样共 62 帧，均通过机位检查。

- [高低配对校准](evidence/sensor/README.md)与[RGB、光轴深度图](evidence/sensor/high_low_calibration.jpg)复核完成。旧 EXR 版本差异、V 翻转负控、地面点及 198 条独立射线均有记录。[实拍可行性](evidence/real.json)另记。
- `pilot_001` 从 24 个配对点各选一档，另有 6 张查询、8 张图库。首次 `pilot_build_001` 遇整帧在 0.5 m 内，旧检查因缺比较点中止。两高度 p004 均是 307,200 个近点。保留全部输入，将第十四阶段训练侧检查扩至全部相机并列出零贡献，原程序和数值门保留。`pilot_build_002` 通过。初版外层计时只得到沙盒启动器的 RSS，`003` 改为同时记录内部工作进程后复跑。
- [小样计时与任务](evidence/pilot/times.json) · [实际融合](evidence/pilot/audit.json) · [挂载核验](evidence/pilot/reopen.json) · [逐帧评分](evidence/pilot/frames.csv)。`pilot_pack_001/render_001/task_001/score_001` 均完成。以下正式结果不合并该批或此前任一回归。

## 冻结和开发

- 协议 `fc38e43`、三份清单和分配 `ad2e8f1`，正式输出 `icl/main_001`。清单 6,548 个候选光心及近锥均通过。`ops/dev_A_001` 跑完七组 A 的开发与重复，两次同输入重建的低位 Q20 变化均为 0。[有效深度](evidence/dev/paired_range.json)中 15 对位姿的两档量程内均无读数。每组按 362 张原预算，347 张向 TSDF 贡献深度。
- [开发决定](evidence/dev/trigger.json)记录 A 主差 60.278 个百分点。`df6ff40` 在读取 M36 得分之前登记唯一可选对照。开发差 2.861 点、最大段差 7.525 点，触发 G36。标定和主增益也触发 E2。[高斯试跑](evidence/dev/gaussian_pilot.json)仅检验重开，`ops/dev_C_001` 两臂均独立从步 0 训练。
- [支架与隔离复核](evidence/review/) · [独立通行复查](evidence/physical/) · [恢复演练](evidence/recovery.json)。开发投票复核 `support_dev_002` 对复建误查不存在的 `inputs/H_r`，在读取前退出。`003` 使用共享 H/M90 和各自独立的复建网格，验证旧三项并完成新两项。未改原始得分。

## 高斯与第二锁准备

- `dev_C_001` 从冻结的 H 与 M90 各自的 362 张 RGB-D 初始化和独立训练。H 与 M90 分别使用 60,000 个初始点、50,000 步，每帧访问 138–139 次。两次 [CPU 直接从 PLY 合成](../../scripts/phase14/review/gaussian.py)检查相机与 alpha。三张训练机位的深度误差仅为工程核对。
- `drive_002` 复跑同轨迹。两个独立容器的进程均以 0 退出。接触、轨迹、刚体姿态及九个外参请求文件分别逐字节相同。两个 `drive/kit.log` 各有 17 条无显示设备的 NVML、Vulkan、CUDA 和图形初始化 Error，完整保存在服务器。本项只有 CPU PhysX 及另行离线渲染的证据，不含 Isaac 显卡渲染、视觉控制或实车结果。
- `tests_001` 的 20 个核心、25 个第十二至十三阶段和 19 个本阶段测试均通过。`trace_dev_001` 追到具体像素，`materials_001` [表面组和世界三角形](evidence/dev/surfaces.json)，`plot_dev_002` 取得学习页的同机位图。`dbc7573` 在生成确认真值前补齐独立物理入口冻结核对，保留原 worker 的判定和分母。`push_004` 核对远端 SHA 和四条旧引用。

## 探索、封存和确认

- `explore_001` 的选择器只打开 72 张共同高位深度。实际分配于 `451fbf2` 提交，实读核验于 `8e6a815` 提交。探索 M36→G36 的 Q20 为 95.2881%→96.0111%。两段与正式区域存在足迹交叠。由 72 张共同深度得到几何优先级，不能按实际低位效果改排。
- `verify_lock_001` 核验 90 个不同开发节点，共 96 次，重算 0。`seal_001` 于上海 10:56:40 记录 [第二锁](confirmation.json)，`525e17f` 先提交再启动 `confirm_001`。九组资产、四组二次渲染、第二份 90 帧分配、各物理候选和 106 项代码或配置均有摘要。`push_005` 已回查锁定提交。原始确认图、候选资格和通行标签在第二锁之后才生成。
- `confirm_001` 的 H / M90 确认四高度同输入复建差均为 0。另一批 90 个低位机位与第一份重合 25 个，仍改善 45.0181 个百分点。发布后复核脚本增加种子 13 的标签置换、前五尝试回查、图库表面追踪及分摊成本，未改锁内代码。
- `cold_001` 由 `648fbb8` 在独立目录启动，使用 `drive_002`。采样和网格起步与 `confirm_001` 的后段在 CPU 并行，重型 GPU 工序由共享文件锁串行。两次运行同一组机位，不能增加空间统计量。

## 正式输出和复查

- `ops/confirm_001` 在 `525e17f` 上开始，PID 2082587，`main_001/_attempts/1798081005721867551`。47 个新节点，上海 11:08:35 退出 0。`verify_full_001` 在 `_attempts/1798081719316760739` 复核 143 次，137 个不同阶段，零重算。`support_full_001` 在 `diagnostics_001` 验证 15 项。`gallery_full_001` 在 `gallery_trace_001` 追 864 个图库视角和 800 个固定排名。`corner_001` 只读追查 `g014` 与确认反例。独立确认复核在 `review_confirm_001`，第一次图库路径猜测有误，改按原运行回执定位，失败日志保留。
- `tables_002` 相对 `tables_001` 只将 A 的空 alpha 比较列留空，更新表摘要。`figures_002` 解决两条混合曲线遮挡，`cases_002` 仅索引目录改变。`recount_full_001` 在 `derived_001` 形成含独立物理的分组表。终端打印分别注明 pooled 和 segment-mean。无锁内源码变化。代码、摘要、106 个锁定依赖均在本分支。
- `physical_formal_001` 的 `reference_confirm` 进程 2082820 扫完诊断候选，耗时 1,167.48 s。`confirm_H`、`confirm_M90`、`score_confirm` 均退出 0。首次查因目录 `inspect_confirm_misses` 无可用回执，按[物理记录](evidence/physical/README.md)使用 `inspect_confirm_misses_r02` 的独立重读。四阶段审计与两个反例分别见 [confirm_audit.json](evidence/physical/confirm_audit.json)、[confirm_misses.json](evidence/physical/confirm_misses.json)。审计通过只说明可复算。
- `delivery_001` 文件复制和逐文件摘要通过，旧校验器按 `dataset_root` 绝对路径拒绝副本。`relocation_test_001` 确认在私有 tmpfs 内才能创建临时别名，原输入目录不可见。每组均先核对 724 个文件，再按原校验器重开，不改历史或原始回执。`delivery_002` 正式重开 8 个 A 与 2 个 C。`delivery_check_001` 使用 Git 内的清单再次比对全部内容及重开结果，`rsync -acni` 差集为空。`portable_receipts_001` 在原物理目录不可用的情况下核实两份随仓库提供的锁定建图回执，并拒绝损坏副本。

## 独立复跑和审计

- `ops/resume_001` 在正式根完整执行恢复命令，143 次核验，零重算。`portable_audit_001` 在只读 Git 归档内运行两条 CPU 命令，未挂载原工作树、数据卷、网络或显卡，历史基线、主表与派生数据逐字节一致。
- `recount_full_002` 更正了 `five50.winning_gallery`。初版在前五新增命中时总是记第一张图，现记前五里首个合格项。两版 JSON 只变了这个字段，所有 CSV、首位分布、得失及判定保持不变。`tests_002` 的 20+25+19+10 项通过，另从两份开发小表重算。补充检查缺少表摘要、串用运行号、错配时间步、伪造内点和交付件依赖原目录等情况。
- `readme_check_001` 按独立复核意见修订后复验六组质量、定位与成本行和物理分母。全高高斯确认定位阶段 4.39488 s，表中保留两位小数为 4.39 s。`tests_003` 的 77 项通过，新增跨运行初始点和两种重复波动的检查。
- `training_trace_001` 用 CPU 只读映射四份完整断点。每份从第 0 步开始，按种子 42 独立重建每轮排列，逐个比较 50,000 个实际访问下标。每组两次的配置、初始点和训练实现相同，第 100 步的第一个记录窗口已有损失分项差异。第 601 步 H 的高斯数为 66,344 / 66,347，M90 为 68,237 / 68,236。原始检查在[访问次序](evidence/cold/training_order.json)和[复跑配方](evidence/cold/recipe.json)。未把差异归到某个具体算子。
- `icl/review_cold_001` 对 [H](evidence/review/cold_gaussian_H.json) 和 [M90](evidence/review/cold_gaussian_M90.json) 的初始点、相机索引、各 724 个训练文件及缓存、完整 SH3 模型另行复核。首次把导出旋转与未归一化参数直接比较，第二次混淆了组清单与逐文件摘要。保留 `H.log` 和两份 `*_r02.log`。修正审查程序后，分别检查源文件清单和组清单，各抽 127 个高斯，同向单位四元数逐分量相同。在三个重开机位中每组抽 5 个像素直接从 PLY 合成，10 个 RGB 与重开的值完全相同，最大轴向深度差约 1.43 微米。只说明导出和观察器一致。
- `physical_replay_001` 用新输入和新 TSDF 构建支撑、栅格与碰撞，独立重扫原始 OBJ，确认扫描用时 1,196.60 s。`physical_compare_001` 核对两次各 15 个独立进程、两次驾驶、候选集合、真值、预测及路径表。逐路径文件全部相同。建图早期入口与封存前挂载检查的版本差异见[复跑回执](evidence/cold/physics.json)，四个确认进程的源文件一致。核实各自实际输入路径后剔除 `dataset_root` 才比较融合配置。时间戳、耗时、绝对路径和关联摘要不要求相同。

### 冷复跑过程中的实际中断

`ops/cold_001` 以 `648fbb8` 启动，PID 2084671，attempt `1798081377208709352`。上海 11:56 检查时原进程及子进程已不存在，锁空闲。原 `run.json` 和 `score/confirm/A_M90_r` 回执仍标为 running，外层无退出码。尽管日志已打印第 160 帧，也不能据此签收。先快照状态、确认 115 份完成回执及 106 项锁内文件，再用原目录、原 `drive_002` 恢复。

`ops/resume_cold_001` 在 `0ea09be` 上启动，PID 2101718，attempt `1798084631577951715`。未签收的评分目录移入 `cold_001/_superseded/1798084631577951715/score/confirm/A_M90_r`。按同一输入和配方重新评分耗时 40.93 s，帧表、各分区表与 `audit.json` 均逐字节一致，115 份既有回执未变，两组训练未重算。中断前未签收的一次评分缺少完整计时，单独保留日志，未加进成功阶段的耗时合计。

上海 12:03:42 恢复正常退出，核验 121 次，复用 115 个不同阶段，计算 22 个阶段。其中仅上述一项为重算，另外 21 项之前尚未开始。[真实中断恢复回执](evidence/cold/resumed.json)保留两次 attempt、原进程缺失的退出状态和逐项摘要。`ops/verify_cold_001` 在 `1798085022387863493` 再次核验 143 次，零重算，12:04:38 退出 0。

`ops/cold_tables_001` 导出 `icl/cold_tables_001` 和 `icl/cold_derived_001`。`ops/cold_pixels_001` 单列 320 行同像素转移。[独立审查程序](../../scripts/phase14/review/cold_results.py)复核两次各 2,920 条逐帧分、640 条重开分、880 条封存排名和 320 条 PnP 记录。两次各 137 个阶段，实际读取记录在统一运行根与行驶根后均为 42,419 对阶段与路径，已打开代码及父依赖相符。[独立回执](evidence/review/cold_results.json)同时记录总耗时和复训差异。[冷跑逐帧表](evidence/cold/tables/frames.csv) · [17,520 条分区记录](evidence/cold/tables/bands.csv) · [并排对照](evidence/cold/comparison.json)

`ops/cold_diagnostics_001` 在 `icl/cold_diagnostics_001` 独立计算并再核验 15 个诊断节点，生成 `icl/cold_{mechanism,gallery_trace,corner,figures,cases}_001`。`ops/cold_cases_check_001` 将 14 份投票档案的 2,240 个数组和全部 10 个同位案例的 90 个数组与原运行逐一比较，摘要、类型、形状及值一致。学习页插图逐字节相同。高斯的统计与图像随复训波动，报告保留首轮图，两次数字分列。

### 在任意机器用两套小表复算

仓库根目录，Python 3.10 以上，无需原始资产。对照脚本检查两套表的输入、初始点、查询、动作请求和独立阶段回执。这里的 `Server source manifests NOT CHECKED` 表示未打开服务器卷。两套逐帧表和数值结论仍会完整核对。下方服务器命令另外核对原始输入和实际打开路径。

```bash
e=study/phase14/evidence
out=$(mktemp -d)
python3 -B -S -m scripts.phase14.replicate "$e/tables" "$e/cold/tables" "$out/compare.json" --tables-only
```

## 在原服务器重跑

原服务器 x86-64、Linux 6.8、i9-14900K、125 GiB RAM，RTX PRO 6000 Blackwell 97,887 MiB，驱动 580.142。配置来自 [server.json](../../scripts/phase12/server.json)，含固定解释器、USD、原生扩展、Torch 权重、机器人和已有 Isaac 镜像。预检时另有作业占显存，轮到训练时实际可用 4,425 MiB。每次 GPU 任务持全局锁并检查 4,100 MiB 门限，磁盘保留 50 GiB。固定 CPU 线程并隔离 CUDA。主机需原有容器、bwrap 和 strace 权限，不安装或更新系统包。

先在本分支根目录的 Bash 终端设置路径。`main_001`、`drive_001/002`、`cold_001` 与以下已登记的目录均保留。

```bash
set -euo pipefail
BASE=/home/dongxianghong/projects
cd "$BASE/fly2twin_phase14_20261224"
W="$BASE/fly2twin_work/phase14_robot_view"
I="$W/icl"
P12="$BASE/fly2twin_work/phase12_tum_real2sim_20261217"
P13="$BASE/fly2twin_work/phase13_real2sim"
CPU="$BASE/s20_work/method_baselines/environments/pgsr_r0/bin/python"
NATIVE="$BASE/fly2twin_work/environment/native/bin/python"
export PYTHONPATH="$P12/fixed/software/usd_python:$P13/physical/run_001/site:$BASE/fly2twin_work/environment/truck/metrics"
export TORCH_HOME="$BASE/fly2twin_work/models/torch"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=3 OPENCV_IO_ENABLE_OPENEXR=1
df -h "$W"
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
python3 -B -m scripts.phase14.baseline
python3 -B -m scripts.phase14 verify "$I/main_001" --through complete
```

**新目录全量。** 已跑过的实例是 `drive_002`、`cold_001` 和 `physical_replay_001`，下面仅将运行号换成未用的时间戳。先保存终端打印的变量。一次全量含小规模高斯试跑、两组 50k、独立复建、探索、确认、二次重开和独立通行复跑。重用的是提交前已锁的试验条件。无需再执行 `seal`。

```bash
id=$(date +%Y%m%d_%H%M%S)
D="$I/drive_$id"
R="$I/cold_$id"
P="$I/physical_replay_$id"
printf '%s\n' "$D" "$R" "$P"
python3 -B -m scripts.phase14 drive "$D"
python3 -B -m scripts.phase14 run "$R" --drive "$D" --through complete
python3 -B -m scripts.phase14 verify "$R" --drive "$D" --through complete
python3 -B -m scripts.phase14.replay_physical "$R" "$P"
for split in dev confirm regression
do
  cmp "$P/score_$split/result/paths.csv" "study/phase14/evidence/physical/${split}_paths.csv"
done
python3 -B -S -m scripts.phase14.compare_physical "$R" "$P" "$D" "$I/physical_check_$id.json"
```

**中断与恢复。** 从 `$W/STATUS.md` 和 `$R/_attempts/*/run.json` 取 PID、命令、根目录和实际 `--drive`。正式根最初四次分段执行尚无总 `run.json`，以 `ops/<编号>/command.sh`、`_state`、各阶段 `receipt.json` 和 `rig.json` 的父目录为准。先用 `ps` 与 `flock -n "$R/.lock" true` 判断是否仍有进程，原任务运行时不要启动第二个。检查空间、GPU 和阶段错误后，保持上面同一 `R`、`D`，运行以下命令。`verify` 只检验，遇失败先查日志。`resume` 复核输入、实际打开的源码和输出摘要，保留被替代目录。同一训练的断点必须匹配配方和源码。独立物理全量入口要求新目录。

```bash
python3 -B -m scripts.phase14 resume "$R" --drive "$D" --through complete
python3 -B -m scripts.phase14 verify "$R" --drive "$D" --through complete
```

正式主根省略 `--drive` 即使用 `drive_001`。`ops/recovery_001` 在独立副本评分到第 20/40 张后给该子进程发送 SIGTERM，故意破坏一次派生文件。两次均只重算 `score/H`，复用前四个节点，最后 5/5 通过，原件不变。[恢复回执](evidence/recovery.json)

## 小表、图和原始证据

上面新运行完成后，同一组变量可用来导表、检查复建差别和重画图。两次运行对照、逐像素复查和训练次序检查需要保留原服务器的 `main_001`。原始命令见 `ops/{tables_002,recount_full_002,support_full_001,figures_002,gallery_full_001,corner_001}/command.sh`。新导出的视觉表用 `--visual-only`，避免误配仓库内的原运行物理表。完整物理复核使用上面逐分区的 `cmp` 和隔离程序自动执行的 `verify-table`。`compare_physical` 额外读取原服务器的 `drive_001`、`main_001` 和 `physical_formal_001`。

```bash
T="$I/tables_$id"
U="$I/derived_$id"
S="$I/diagnostics_$id"
python3 -B -m scripts.phase14.export_tables "$R" "$T"
python3 -B -m scripts.phase14.recheck --tables "$T" --visual-only --out "$U"
python3 -B -m scripts.phase14.replicate study/phase14/evidence/tables "$T" "$U/cold.json"
"$CPU" -B -m scripts.phase14.recipe "$R" "$U/recipe.json"
"$NATIVE" -B -m scripts.phase14.training_order "$I/main_001" "$R" "$U/training_order.json"
"$CPU" -B -m scripts.phase14.repeat_pixels "$I/main_001" "$R" "$U/transitions.csv"
python3 -B -m scripts.phase14.diagnostics "$R" "$S"
python3 -B -m scripts.phase14.diagnostics "$R" "$S" --verify
"$CPU" -B -m scripts.phase14.mechanism "$R" "$S" "$T" "$I/mechanism_$id"
"$CPU" -B -m scripts.phase14.gallery_trace "$R" "$T" "$I/gallery_trace_$id"
"$CPU" -B -m scripts.phase14.corner "$R" "$P13" "$I/corner_$id"
MPLCONFIGDIR="$U/mpl" "$CPU" -B -m scripts.phase14.figures "$R" "$S" "$T" "$U" "$I/figures_$id" --archive "$I/cases_$id"
```

### 查原件

以下相对路径均在 `/home/dongxianghong/projects/fly2twin_work/phase14_robot_view/icl/` 下。服务器 `../STATUS.md` 和 `../ops/` 记录进程、命令、时间、退出与失败。审阅 GPU 日志时用实际进程 PID 和目录内锁，不能仅看终端最后一行。

| 原件 | 路径或定位方法 |
|---|---|
| 主运行与逐文件签名 | `main_001/_state/<阶段>.json` 记录文件 SHA、输入、启动命令和进程。[血缘表](evidence/tables/lineage.json) 的阶段名、提交、attempt 和 receipt 对应 `main_001/_attempts/<attempt>/<阶段>/{receipt.json,log,worker.time,reads.json,open.trace}` |
| 图像和位姿 | `main_001/{lists,capture,inputs,observe,local,score,reload,rescore}`。行键用 `run/split/asset/id`，位姿见同名清单，`asset` 的 A/C 表示网格/高斯，`_r` 沿用同一输入，`_b` 只换选帧。`A_H_high` 用高位图库，`world` 为原始场景图库。开发的 `observe/dev/<资产>/gallery` 在两划分中共享。每个 `motion` 只对应九次回放 |
| 视觉产物 | `main_001/package/<组>/scene/scene.usda`、`main_001/train/<组>/model/export/gaussians.ply`、`main_001/train/<组>/fit/restart.pt`。固定高斯配置见 `training_spec.json`。`diagnostics_001/support/<划分>/<组>/votes.npz` 为每个样点的投票 |
| 物理 | `drive_001/drive`、`drive_002/drive`、`physical_formal_001` 和 `physical_replay_001`。逐行键为划分加路径 ID，分组列为地图、实载碰撞与合取的 H/M90。`audit.json`、`launch.json` 和 `opens.log` 绑定所属独立进程、真值和实际文件 |
| 衍生表与反例 | `tables_002`、`derived_002`、`mechanism_001`、`corner_001`、`gallery_trace_001`、`cases_002`。NPZ 保存同位原始 RGB、深度和整帧误差分类。按 [index](evidence/cases.json) 取出，0 无真值、1 缺测、2 超差、3 达标 |

### 从服务器取回交付件

[交付回执](evidence/delivery/report.json) 对应 `delivery_002/payload`，4,655 个文件，5,156,151,962 字节。包含 8 套网格、2 套完整高斯及断点、两套通行资产、构建输入和 10 个机位的对照数组。仓库只提供[相对路径](evidence/delivery/files.txt)、[摘要](evidence/delivery/SHA256SUMS)、轻量证据和报告图。原始模型、纹理和日志不在 Git。仅在已有访问权限且满足[来源许可](../phase13/external.md)的设备取回。

```bash
python3 -B -S -m scripts.phase14.check_copy "$I/delivery_002/payload"
python3 -B -S -m scripts.phase14.check_copy "$I/delivery_002/payload" --reopen "$I/check_$id"
```

第一条只做 SHA-256 校验，第二条使用原服务器的隔离环境与 GPU。两条在 `delivery_check_001` 里联合验证。`local_transfer_001` 还在断网环境使用同一份 `--files-from` 清单实际传输，再隐藏源卷，只挂只读副本和 Git 中的校验脚本、摘要。4,655 个文件均独立且逐个验证通过。[本机取回回执](evidence/delivery/local_transfer.json)。如已在授权接收机上取得本研究分支，在其仓库根设置 `SERVER` 为 SSH 别名，再用以下命令。本轮没有向其他机器传输大资产。

```bash
src=/home/dongxianghong/projects/fly2twin_work/phase14_robot_view/icl
dest=$(mktemp -d)
rsync -a --partial --files-from=study/phase14/evidence/delivery/files.txt "$SERVER:$src/delivery_002/payload/" "$dest/"
python3 -B -S -m scripts.phase14.check_copy "$dest"
```
