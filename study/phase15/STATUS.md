# 第十五阶段执行和恢复

上海 2026-12-29。研究树 `/home/dongxianghong/projects/fly2twin_phase15_20261229`，分支 `research/phase15-task-driven-real2sim-2026-12-29`。本地及远端 main 起点均为 `5e3eab9b337a3b4ebe4b4d27c3299252bfa50620`。原 `fly2twin` 目录在旧阶段分支，其未提交配置、任务书及其他文件原样保留。工作树当时的旧配置与启动目录不同，按启动目录生效的 AGENTS 角色表分工。决策为 gpt-6.3-astra xhigh，两位房间和选点实施为 gpt-6.2-sol xhigh，独立复核为 gpt-6.2-astra xhigh。主进程负责协调、协议、实验执行、数据接口、证据与汇总。没有覆盖旧批次或原目录配置。

服务器运行根 `R=/home/dongxianghong/projects/fly2twin_work/phase15_task_real2sim`。先查 `$R/STATUS.md`、`operations/<作业>/pid`、实际进程和锁。每个作业的 command.sh、start、end、time、log、exit、commit、status 在同目录，未退出时不重复启动。建图另查 `<场景>/<运行>/_state` 和 `_attempts/<编号>` 的父摘要、PID、打开清单和内部峰值。定位另查 `<场景>/<运行>/<拆分>/receipts`、各节点的 audit.json、opens、time、result。恢复先逐字节验收，已完成节点可复用，失败进程或缺文件不作为无解。

## 时间线

| 上海时间 | 作业与检查 |
|---|---|
| 14:51 | `preflight_001` 启动时空闲磁盘约 1.4 TiB，GPU 已用 82,734/97,887 MiB。第十四阶段三项自检，数字 10 30 20 150 157，视觉与完整性通过，新增静态误放检查失败。 |
| 14:53–14:56 | `weights_001` 与 `kornia_001` 仅添到运行根 tools，网络首次 metadata 超时后重试成功。下载 46,336,731 字节，87.46 s。第一次清点将 C 正深度与带 alpha 的旧有效数相等，核对原代码后 `intake_002` 仅核 C RGB，实际 1,504 文件。独立位移、双向正负控与先采校准见 evidence/calibration。 |
| 14:58–15:05 | `7b27176` 首锁。首例 `demo_001` 及 `icl/replay_001` 的 regress、diagnose。四组历史原排名及 800 个候选复现，完整返回矩阵最大绝对差 0。独立审阅从原图复做三例，从匿名流重组八份输入摘要，重算旧 confirm 全部对应掩码和深度有效索引。 |
| 15:06 | `9146c54` 先锁采集评价器，再运行 `icl/select_001`，`5f5d8ab` 提交六套清单，`ground_001` 从各自 362 张观测构建。独立重算两策略各 36 步、三个随机种子，核验移除及扰动两次实读。 |
| 15:08 | 预审发现祖先提交不能证明实际授权。在新室其余观测发放前用 `016b7b0` 加核正式锁、授权项和源码摘要。首次测试缺少 USD 的 PYTHONPATH，按 server.json 补齐后 `permit_negative_002` 对无正式锁的旧祖先拒绝通过。 |

| 上海时间 | 进展 |
|---|---|
| 15:09–15:13 | `cases_001` 以封存对应回溯旧 confirm。六组 `icl/build_001` 共完成 36 个节点，`selected_trace_001/002` 核验选点预测和实际选源。 |
| 15:14–15:16 | `resume_ground_001` 原命令校验 36、重算 0。`verify_replay_001` 验证 regress、diagnose 各两拆分。开发 `acquisition_001` 持锁重排六组，共九组匹配与求解含三组固定前五。 |
| 15:17–15:18 | `expansion_001` 和 `verify_acquisition_001` 通过。T36 比 G36 丢 6 帧，新增 3 错解，充分对应查询少 13。开发 W 独救为零，两项扩展条件均不成立。决策层另从矩阵复核。正式确认仅 H、M36、M90、W，含同输入 M90 重建。发放前核实了相机表、路径和 2 m 平面重开，显式绑定房间输入目录及图库摘要。 |
| 15:18 | `7121d88` 为确认锁生成代码，`freeze_001` 在其余构建/确认图像均未生成时锁定预备目录、分组、所有相机、权重、开发负结果与命令。协议和选点公式保持首锁。 |
| 15:18–15:20 | 第二锁 `152b514d21c63ef8e9b9f2ed14f2414906e1999c` 提交后，`room_capture_001` 依锁向 H/M36/M90 发放各 72+290 张，`verify_construction_001` 核对 3 组。每组只读本组和共同先采。未触发扩展或高斯对照。 |
| 15:20–15:25 | `room_build_001` 三组的建图、打包、独立进程重开 9 节点全新执行。Open3D 写 PLY 提示颜色裁到有效范围，保留原输出。复核照片和回退顶点色的抽样共 71,637 通道，误差 P95 为 1。`cpu_core_001` 20 项、`cpu_extended_001` 33 项通过。 |
| 15:25–15:29 | `room_eval_capture_001` 在重开完成后首次发放 96 个图库机位及 80 张高低查询，`verify_confirmation_001` 核对。`room_quality_001` 复用 9 节点、新算 6 节点。`room_bench_001` 运行 `room/formal_001` 的 11 组，E1–E4 正确 15、12、0、0，各 40 查询。`verify_formal_001` 通过。 |
| 15:29–15:33 | `room_rebuild_001` 在 `room/rebuild_001` 重新建模 5 个阶段，重用 0。`room_repeat_001` 在 `room/repeat_001` 从原 M90 前五重新做两组匹配、求解和评分。E3 与 E4 均 0 正、0 错、40 无，同输入主差波动 0。原组和复测核验均过。`rank_trace_001`、`sensor_review_002`、`measure_context_002`、`check_edges_002` 为事后只读诊断。 |
| 15:33–15:37 | `tables_001`、`ledger_001`、`effects_001` 导出表与访问凭证。`independent_replay_001` 重做四套排序、双向检查、1,200 次候选 PnP 及两批独立射线。`negative_001` 五项检查全过。`264b470` 的结论表和命令已推送并核远端。 |
| 15:37–15:41 | 独立复核者在两个空目录从上述 Git 提交归档，标准库重算 154 种条件的 6,160 个查询、30,800 个候选、1,863 条配对及 27 条交互。另从服务器 NPY、NPZ 和 z 抽取 8,400 个原匹配组及全部 30,800 个深度索引，比对全部通过。人为移走 `attempts.csv.gz` 后退出 1 且报告丢失路径。 |
| 15:46–15:50 | `docs_geometry_001` 只用新室 GLB 复算几何、清单，10 文件与冻结版字节一致。`8370d43` 保留独立脚本和原始收据，`docs_recount_001` 重跑通过。`d99c36c` 增加服务器核验，`verify_package_001` 40.85 s、峰值 426,872 KiB，查收 36+15+5 个资产节点，重算建模 0。决策复核签核停止条件。审读补正了像素回退色、传输计时、冷载首帧和选点输出的说明，未改变评分。 |

[首锁](evidence/locks/development.json) · [主工具锁](evidence/locks/primary.json) · [选择封存](evidence/locks/icl_selection.json) · [触发决定](evidence/locks/expansion.json) · [第二锁](evidence/locks/confirmation.json) · [作业版本、PID、起止、资源、退出和日志散列](evidence/tables/operations.csv) · [独立复核原始回执](evidence/review/portable.json)

## 当前可执行的核验

**在研究树根执行。** 最短命令仅需 Python ≥3.10 标准库和同一提交的文件，不依赖服务器。小表校验使用封存的输入和结果，无法从 Git 中还原原始 RGB 和模型。禁止启用 `python -O` 跳过研究脚本断言。

```bash
python3 -B -m scripts.phase15.recheck
python3 -B -m scripts.phase15.recheck --lesson
python3 -B -m unittest -v scripts.phase15.test_portable
python3 -B scripts/phase15/review/independent_recount.py "$PWD"
```

**服务器本地核验。** 使用 [server.json](../../scripts/phase12/server.json) 的现有解释器和目录。第一条按 23 个原目录的全量 SHA-256 清单再验身份、原锁、相机发放、所有阶段与两种重算。第二条是独立复核者的原图、AlexNet、PnP、双向遮挡及 C++ 射线复核，使用服务器的 `p1_3dgs` Python、CPU 和临时编译目录。两条均已实跑。需要带历史的研究工作树核验 Git 发放锁，且服务器端收据有原始绝对路径。

```bash
bash scripts/phase15/review/verify_server.sh
bash scripts/phase15/review/run.sh
```

`verify_package_001/log` 的 SHA-256 为 `814e655b0ae1d23a72a2b14ef8eb8eb0d6357e4391403bd345b3c0fde3012dc7`。`independent_replay_001/log` 与 `room/review_001/full-check.log` 一致，均为 `fa8178f78bd4ba059dea372ba039d2aa2043d7406d444b3459e535e5d5133066`。独立干净归档程序为 `$R/room/portable_review_001/check.sh`，基于 `264b47086c462acb0407f16687df1641e838f68a`。该收据中的脚本哈希指向服务器原文件。入库的两个 `independent_*.py` 仅各去掉文件尾额外空行，已对字节差并复跑。

## 实验时执行的指令与断点

下方记录本次命令，变量均相对研究工作树。已完成的选点、制锁和发放不再执行。现有批次优先使用上面的只读核验。历史命令的详细参数、环境与代码版本以 `$R/operations/<作业>/command.sh`、`$R/job`、`commit` 和 `status` 为准。时间线采用上海时区，阶段 JSON 另有 UTC。首次调度依据小样预估 2–5 小时、40–80 GiB。实际工作节省了未触发组与历史数据获取。

```bash
cd /home/dongxianghong/projects/fly2twin_phase15_20261229
R=/home/dongxianghong/projects/fly2twin_work/phase15_task_real2sim
H=/home/dongxianghong/projects/fly2twin_work/phase14_robot_view/icl/main_001
I="$R/icl"
C=../s20_work/method_baselines/environments/pgsr_r0/bin/python
U=../fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

**历史回归和 ICL 开发。** `intake_002` 校验 1,504 份原始文件，`pilot_001` 和 `geometry_001` 只用旧标定小样。首锁提交后才运行 demo 和两拆分。实际 `regress`、`diagnose` 各先启动 `--infer-only`，每份任务清单写完才能由独立进程判分。下方按依赖顺序列示，任务间可能有 CPU 复核并行。

```bash
"$C" -B -m scripts.phase15.intake "$H" "$I/intake_002"
"$C" -B -m scripts.phase15.pilot "$H/../pilot_001/pool/rgb/g0_h018.png" "$I/pilot_001"
"$C" -B -m scripts.phase15.geometry "$H/../pilot_001" "$I/geometry_001"
# 开发前提交 7b27176
"$C" -B -m scripts.phase15.demo "$I/demo_001" "$H"
for split in confirm dev
do
    "$C" -B -m scripts.phase15.bench regress --split "$split" --run replay_001 --infer-only
done
"$C" -B -m scripts.phase15.regression "$I/replay_001"
for split in confirm dev
do
    "$C" -B -m scripts.phase15.judge "$I/replay_001/$split/regress_jobs.json"
    "$C" -B -m scripts.phase15.bench diagnose --split "$split" --run replay_001 --infer-only
    "$C" -B -m scripts.phase15.judge "$I/replay_001/$split/diagnose_jobs.json"
done
"$C" -B -m scripts.phase15.decision primary
# 工具锁 9146c54
"$C" -B -m scripts.phase15.select study/phase14/lists/build.json "$H/capture/build/data" \
  "$I/select_001" --phase14-groups study/phase14/lists/groups.json \
  --phase14-guide "$H/guide" --protocol study/phase15/protocol.md
# 六组选择锁 5f5d8ab
"$C" -B -m scripts.phase15.ground --scene icl --run build_001 --groups M36 G36 T36 R36_13 R36_37 R36_73
"$C" -B -m scripts.phase15.bench select --split dev --run acquisition_001 --primary X
"$C" -B -m scripts.phase15.expansion
```

**确认、复建。** 房间资格、标定、72 先采见[准备记录](room/README.md)，首交源模型的 SHA-256 为 `b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56`。`freeze_001` 在 `7121d88` 运行 `"$C" -B -m scripts.phase15.confirmation` 时，`prep_001` 尚无 `capture_001`。第二锁提交后以下七条依次执行。

```bash
PYTHONPATH="$U" "$C" -B -m scripts.phase15.release construction
"$C" -B -m scripts.phase15.ground --scene room --run build_001 --groups H M36 M90 --through build
PYTHONPATH="$U" "$C" -B -m scripts.phase15.release confirmation
"$C" -B -m scripts.phase15.ground --scene room --run build_001 --groups H M36 M90
"$C" -B -m scripts.phase15.bench confirm --scene room --split confirm \
    --capture prep_001/capture_001 --run formal_001 --build build_001 --primary X
"$C" -B -m scripts.phase15.ground --scene room --run rebuild_001 --groups M90
"$C" -B -m scripts.phase15.bench repeat --scene room --split confirm \
    --capture prep_001/capture_001 --run repeat_001 --build rebuild_001 --primary X
```

**恢复证据。** `resume_ground_001` 实际重复 ICL 的原始 `ground` 命令，核验 36，计算 0。新室 `room_quality_001` 从 `--through build` 继续，9 个已有节点均校验复用。下列核验在原目录实跑通过。`--verify` 不补算缺件。故障恢复先核 PID、`exit` 与锁的实际持有者，未退出不重发。无活进程时核父摘要和已完成阶段，未完成的普通节点用对应 `command.sh` 在原版本和相同环境下续跑。输入或实现变动另建运行目录。若已有发放图像却缺收据，保留暂存、日志和原件，发放器会拒绝再次生成，先排查实际写入和授权。算法无解与作业异常分别记录。

```bash
"$C" -B -m scripts.phase15.ground --scene icl --run build_001 --groups M36 G36 T36 R36_13 R36_37 R36_73 --verify
"$C" -B -m scripts.phase15.bench select --split dev --run acquisition_001 --primary X --verify
PYTHONPATH="$U" "$C" -B -m scripts.phase15.release confirmation --verify
"$C" -B -m scripts.phase15.ground --scene room --run rebuild_001 --groups M90 --verify
"$C" -B -m scripts.phase15.bench repeat --scene room --split confirm \
    --capture prep_001/capture_001 --run repeat_001 --build rebuild_001 --primary X --verify
"$C" -B -m scripts.phase15.inventory server --verify
```

## 数据定位和保留

[目录级 SHA-256 清单](evidence/tables/server.csv)每行对相对文件名到文件 SHA-256 的有序 JSON 取 SHA-256。共计 8,344,055,483 逻辑字节。`$R` 含工具、试跑、审计与日志约 7.9 GiB，当时卷余量约 1.4 TiB。主表只记录正式来源和注明的复测。作业索引是封存时的快照，之后的文档检查与发布以服务器状态为准。

| 位置 | 可恢复的内容 |
|---|---|
| `$H/capture/{build,dev,confirm,gallery_low}/data`、`$H/observe/dev/A_M90/gallery` | 历史 W 池、低位真值、重建图库。`cold_001` 和交付节选均未用来替代原图库。 |
| `$R/tools/{loftr,kornia}`、`../fly2twin_work/models/torch` | 单套 indoor 权重、隔离依赖和公共缓存。版本见确认锁，模型摘要见开发锁。需要 bwrap、strace、Open3D、USD 和 CPU 质量评估依赖，重跑 X 需 CUDA。GPU 任务共用 `../fly2twin_work/.phase12-gpu0.lock`，每次核可用量 ≥4,100 MiB 和磁盘 ≥50 GiB。 |
| `$I/select_001`、`$I/build_001`、`$I/acquisition_001/dev` | 选择器实读与反事实隔离、各组单独输入、图集、重开场景、观测、分组评分。`$I/trace_001` 与 `$I/loss_002` 为事后逐点支持分析。 |
| `$R/room/prep_001`、`$R/room/release_001` | 原始 GLB、锁定相机、额外标定、先采、`capture_001` 和发放审核。`room/{build_001,rebuild_001}/package/M90/scene` 为两份独立资产。 |
| `$I/replay_001/{confirm,dev}`、`$R/room/{formal_001,repeat_001}/confirm` | `rank/<库>/ranks.json` 全排序，`match/<组>/pixels/result` 原始像素对应，`matches.npz` 对应、分数和分格掩码，`intervene/<组>/pnp/result` 与 `solve/<组>/pnp/result` 为匿名估计，`scored/<阶段>/<组>/<模式>.json` 为事后判分。 |

研究分支仅作常规同名推送。发布日志位于 `$R/operations/publish_*/`，最终 SHA 在服务器 `STATUS.md` 和交付回复中，避免把自引用的提交号写进提交本身。原主线、展示分支、历史资产与工作目录保持原状。
