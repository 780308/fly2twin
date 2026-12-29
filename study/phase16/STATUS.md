# XVI 实验与恢复记录

## 工作区和运行账本

2026-12-29 从 `d42357cf70e4dfc0a5c2a70a0efee01affd8a80e` 建立独立工作树 `/home/dongxianghong/projects/fly2twin_phase16_20261229`，研究分支 `research/phase16-localization-retrieval-2026-12-29`。启动时远端 main 为 `5e3eab9b`，不含 XV。工作目录的 AGENTS 与 Codex 配置沿用原用户目录的现行版本。原主树的修改单独记录，只读保护。启动前未发现同任务产物或进程。

服务器根 `/home/dongxianghong/projects/fly2twin_work/phase16_localization_retrieval` 简记 R。`R/STATUS.md` 为追加式进度，`R/operations/<job>` 下有 command.sh、pid、start、end、log、time、exit、commit、status。每个盲推断步骤在目录旁保存 `*.receipt.json`，含源码与输入摘要、PID、时间、输出清单和状态。匿名数组对应关系归属各 rank 的 ranks.json、各 match 的 index.json，工人目录中的 audit.json、opens、time、err 记录实际命令、成功打开、资源和退出。直接部署另有同级 `*.launch.json` 与首层 opens。读权限由只读文件系统和匿名管道实现。每次 X 都先读卡 0 余量，使用 `fly2twin_work/.phase12-gpu0.lock` 串行，至少 4100 MiB 显存、50 GiB 空闲磁盘。历史数据不做写入根。

恢复时先看最新日志、PID 实际命令及锁。运行中不重复启动。有完整回执的步骤仅在源码、父输入、输出文件都吻合时复用。部分失败留原现场，改输入或代码后换版本。完整目录及文件摘要参见 [输入锁](evidence/locks/inputs.json) 和 [开发锁](evidence/locks/development.json)。未变的脚本可用服务器原指令重验。对不支持续跑的冷实验务必换新目录。

| 里程碑 | 已执行、可追溯入口 |
|---|---|
| 历史回归 | historical_001、history_server_002。history_server_001 因切换工作树使旧绝对父路径不符而退出，回到 XV 原树后通过 |
| 开发锁 | `1eeb515` 在新评分前锁定协议，`31e9113` 固定同预算名单，`05b620a` 在触发前瞻后固定两份新名单 |
| 大厅输入 | room/geometry_holdout_001 只含几何。gallery_001 与 gallery_002 为独立进程。gallery_verify_002 和 gallery_world_audit_001 验证投影和恢复区域 |
| 全库与反向 | room/pilot_001、cross_001、dev_001。full_dev_SIFT_repeat_001 原命令命中 8 阶段、重算 0。full_dev_X_verify_001 同样逐项重验。shuffle_001 新进程反序 |
| 外部检索 | external/vpr_d61b642/calibration_001。研究组件校准单列，正式迁移见 dev_001 的 rank/NetVLAD。`dc0a369` 固定唯一额外提名 |
| 客厅 | icl/build_001、build_quota36_001、localize_001、support_002、support_correspondence_001。旧三随机与三站替换随机分开 |
| 独立审查 | [证据](evidence/review/independent) 含相机、几何、掩码、原始图重提、四格、全库、ICL 与外部提取 |
| 权限与确认预检 | authorize_dev_test_002 在 24 个开发条件上通过，拒绝缺组、替换排序、错深度和错名单。确认阶段运行及复核另记 |
| 完成确认 | `373ebd2` 是确认锁，`new_001_release` 开始发放。包括发放和之后的 alex、netvlad、sift、x、choice、score 共七步，全部 exit 0。全 24 组一次封存。`review_release_001` 独立重渲通过 |
| 部署和回归 | `room/direct{00,11}_001`、`room/repeat{00,11,Net00,Net11}_001`、`icl/reg{Alex00,Alex11,Net00,Net11}_001`。`repeat_audit_001`、`review_room_reruns_001`、`review_icl_regression_001`、`review_adoption_001` 通过 |
| 18 低位 | `56904dc` 先锁后发。`icl/select_quota18_001`、`build_quota18_001`、`low18_001`。`review_low18_002`、`review_low18_repeat_003`、`review_quota_replay_004` 通过 |
| 数据交付 | `export_final_001`、`export_selection_001`、`tables_002`、`figures_002`。独立单图计时 `vpr_singleton_latency_001` 仅旧开发集。`inventory_001` 与 `inventory_readback_001` 已逐文件封存、回读 |
| 可复算性 | 首次干净归档 `archive_001` 基于 `02384b2`。XV 与 XVI 复算、单帧课例、98 条件和测试通过。后续增加逐对交集统计、报告和复查脚本，末次归档回执另存服务器 |

## 运行边界与索引

- [主报告](README.md)是结论入口。历史回归、交叉、两个大厅全库、图库 2×2、外部组件、换点、一次性确认、客厅回归均已完成。工程门为大厅限定，ICL 回归有新增严重错误，V00、M36 和物理限制保持。没触发整库无解与榜内错选的额外诊断，也没使用后备描述子。没有等待中的训练或新确认。
- 主代理定协议、组织盲流程、整合和审查。按原项目配置明确指定决策复核 `lead16`，图库、选点、外部方法三项分开实施，`reviewer16` 从原件独立验算。分时交接，每次不超过三个并发子代理。确认时未让实施者按结果改参数。研究分支独立推送，未合并 main 或改 gh-pages。
- [运行索引](evidence/runs.json)是实验快照，包含入册时结束的 160 个作业，包括撤销或失败的尝试。每项带实际运行目录、父提交、PID、退出状态、实测秒和主进程族峰值 KiB，另附 command.sh、status、time、log 摘要。公开模块调用保留原命令。下载、临时 shell 和内联代码只给现场路径及摘要。作业启动时可能有本阶段尚未提交的代码，因此仅凭 HEAD 不能复原每个字节，须结合原始父摘要、工作区状态、协议锁和回执。
- 59 处服务器输出按相对文件名、长度和 SHA-256 建立清单，逻辑总量 11,120,082,729 字节。计入重复、失败和外部材料，不等于净磁盘占用。包括 `R/room`、`R/icl`、`R/external` 及独立复核产物。不计 Git 归档测试副本、第三方环境、.git 和日志目录本身。完整清单在 `R/inventory/physical_001/*.json.gz`，公开索引含绝对路径和摘要。快照以后的交付作业由 `R/STATUS.md` 和 `R/operations` 续记，避免清单自引用。
- [数值包](evidence/bundles/index.json)只含排名、分数、姿态、计数、时间及父指纹。全库按 `banks/<分片>/pairs` 枚举，候选键含 scene、split、q、g、tool 和 local_rgb、depth_id。自排 V00、V10、V01、V11、W 以 `orders` 回查，`scores[q][i]` 对应 `ranking[q][i]`。`series` 给出实际组合。一个站组的 `local_inputs` 只存求解使用过的并集，完整 96 图的 RGB 和 z 摘要另存 [source_index.json.gz](evidence/selection/source_index.json.gz)。
- `summary.csv` 的 `all`、段名、`except_段名` 分别为 40、10、30 帧。`queries.csv.gz` 的 `checked_n` 限制局部候选解释范围，部分名单的首个解只在实际前五内找，`U` 记 NA。`paired.csv.gz` 逐 ID 的增失按目标减参考，`wrong_added` 与 `severe_added` 均指新增错误。`cost.csv` 中 `from_full` 和 `from_subset` 是按已测分项累加，`cold_direct` 才是无推断缓存的现场直跑。`quality*.csv` 同时保留 historical 和 rebuilt，按 run_type、group、height_cm、segment 筛选，不能叠加重复基准。

## 条件、版本与资源

工作路径以服务器实际目录为准。下列命令以项目根为当前目录，变量用于还原已执行命令。

```bash
P=/home/dongxianghong/projects
cd "$P/fly2twin_phase16_20261229"
R="$P/fly2twin_work/phase16_localization_retrieval"
F="$P/fly2twin_work/phase15_task_real2sim"
H="$P/fly2twin_work/phase14_robot_view/icl/main_001"
C="$P/s20_work/method_baselines/environments/pgsr_r0/bin/python"
G="$P/s20_work/method_baselines/environments/p1_3dgs/bin/python"
U="$P/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$U"
```

- 系统 Python 3.10.12 用于归档。C、G 均为 3.11.16，NumPy 1.26.4，OpenCV 4.11.0。C 使用 Open3D 0.19.0，USD 0.25.11，统计图用 Matplotlib 3.11.2 和 Noto Sans CJK SC。G 环境 Torch 2.7.0+cu128、torchvision 0.22.0+cu128、SciPy 1.15.3，沿用 XV 隔离 Kornia 0.8.2。bubblewrap 0.6.1，strace 5.16。服务器路径与余量下限见[现有配置](../../scripts/phase12/server.json)。单图计时另单列线程和加载口径。
- 首轮 `pilot_001` 实测 2×5×2，X 匹配和 PnP 每对约 64.33、22.24 ms，SIFT 26.74、0.28 ms。X 分配 1,005、保留 1,696 MiB，进程 RSS 1,660,572 KiB。含首次开销线性预估双工具各批全库合计约 436 s，预留 2 GiB/批。T36 初测建模到图库约 40 s，六组初估 240 s 加画质诊断。最终按[运行索引](evidence/runs.json)实测，不用预估值替代。
- 机器为 i9-14900K、RTX PRO 6000 Blackwell Workstation Edition，显存 97,887 MiB，驱动 580.142。GPU 作业在锁内再检查实际余量。历史评分回归与单图检索为 CPU。原始出处、校准、h5py 3.13.0 与 pycolmap 4.2.1 的隔离挂载见 [VPR 回执](evidence/vpr/README.md)。只用本地权重，未改共享环境。
- `F/room/prep_001` 含原始 GLB、lists 和 capture_001。`F/room/build_001` 含 M90 原局部图库和场景。`H/capture/build/data` 为 ICL 已标定观测池，`F/icl/select_001` 和 `F/icl/build_001` 含原策略及历史资产，`H/capture/{dev,confirm}/data` 为旧查询，`H/observe/dev/A_M90/gallery` 为回归图库。原目录均保留。来自原房间或模型的数据不随代码上传。

## 复查与恢复命令

**已执行，最短复查。** 在本工作树或解包后的干净 Git 归档根目录使用系统 Python。

```bash
python3 -B -m scripts.phase16.recheck
python3 -B -m scripts.phase16.recheck --query new0_00_h018
python3 -B -m unittest -v scripts.phase16.test_portable
python3 -B -m scripts.phase16.tables
```

**已执行，服务器原物查验。** `complete_readback_001`、`complete_readback_002` 各通过 300 个已有阶段，0 个重算。脚本需要真实服务器目录，按已有回执逐层核对，最后从数值包重算。`R/job` 只接受新作业名。直接执行下列内层命令即可重验，不复用账本目录名。

```bash
bash "$R/preflight.sh"
(cd "$P/fly2twin_phase15_20261229" && bash scripts/phase15/review/verify_server.sh)
bash scripts/phase16/verify_server.sh
python3 -B -m scripts.phase16.run_index
env PYTHONPATH="$U" "$C" -B -m unittest discover -s recon_core/tests -v
```

**已执行，原图到位姿。** 以下还原 `direct11_001` 实际参数。使用同名目录会被拒绝。复跑时改成从未使用的开发 run 名，两个调用使用相同名字。生成器重开场景，检查原画面后生成检索副本，部署进程的首层只见本组检索所需资产、局部图及 z、图库相机和 40 张原查询 RGB。第二个命令由独立进程读取旧开发真值。查询 ID 固定为这套旧开发机位。不要把其它场景或自行拍摄的照片送入该评分进程。

```bash
trial=direct11_001
nvidia-smi --query-gpu=name,memory.free --format=csv
"$C" -B -m scripts.phase16.deploy \
  --scene "$F/room/build_001/package/M90/scene" \
  --local "$F/room/build_001/observe/M90/gallery" \
  --cameras "$F/room/prep_001/lists/gallery_low.json" \
  --query "$F/room/prep_001/capture_001/confirm/rgb" \
  --descriptor AlexNet --variant V11 --tools X SIFT --run "$trial"
"$C" -B -m scripts.phase16.score --scene room --run "$trial"
```

双工具也实跑 V00。另开四个 X 进程分别实跑两种描述子的 V00、V11。入口及预设参数见 [deploy.py](../../scripts/phase16/deploy.py)。盲排序保存在 `R/room/$trial/rank/ranks.json`，传给局部链的仅是参考机位 ID。不要把 `deploy` 的非确认新目录与已经锁定的 `confirm_001` 混用。

**已执行，构建及离线诊断。** 以下按模块列出原命令或将原来按组分开的调用合写，逐作业的原始参数以 [runs.json](evidence/runs.json) 和 `operations/<job>/command.sh` 为准。工作目录保留时优先验回执，已有输出禁止直接覆盖。

```bash
"$C" -B -m scripts.phase16.freeze --verify
"$C" -B -m scripts.phase16.gallery \
  --scene "$F/room/build_001/package/M90/scene" \
  --local "$F/room/build_001/observe/M90/gallery" \
  --cameras "$F/room/prep_001/lists/gallery_low.json" --out "$R/room/gallery_001"
"$C" -B -m scripts.phase16.pilot
"$C" -B -m scripts.phase16.pilot_score
"$C" -B -m scripts.phase16.cross
"$C" -B -m scripts.phase16.cross_score
"$C" -B -m scripts.phase16.full --tool SIFT --run dev_001
"$C" -B -m scripts.phase16.full --tool X --run dev_001
"$C" -B -m scripts.phase16.room_rank --run dev_001 --descriptor AlexNet
"$C" -B -m scripts.phase16.room_rank --run dev_001 --descriptor NetVLAD
"$C" -B -m scripts.phase16.room_cases --run dev_001 --world --verify
"$C" -B -m scripts.phase16.score --scene room --run dev_001 --verify
```

`room_cases` 以 `--verify` 只核旧表。若在隔离恢复根首次生成开发条件，原作业有分组传入 `--descriptors`、`--tools` 的版本以及 `--world` 对照，依次见 `dev_own_*`、`dev_control_*` 和 `dev_net_001`。`full` 每工具分片 0–3，每片 960 对。开发和确认均已完成全部 16 片。实际 SIFT 同参数重入只校验，X 的 `--verify` 只校验。各片的订单、坐标和解分别在 rank、match、solve，`full/<tool>/seal.json` 为集合摘要。`.receipt.json` 的 `parents` 保留实际代码、参数和输入，变化时换 run。没有合格父输入时不会把空缺当成算法拒绝。

**已执行，ICL。** 首先按锁执行 `selection_t36_gallery_002`、`selection_replacements_001`、`selection_quality_001` 建库并核分母。`icl_T36_001`、`icl_anchor_001`、`icl_replacements_001` 分批执行独立和固定名单的并集。条件满足后执行配额和探针，18 档的两个定位作业在不同组上写入同一盲运行。原调用摘录如下。

```bash
"$C" -B -m scripts.phase16.selection_build --groups T36 --through gallery
"$C" -B -m scripts.phase16.selection_build --groups T36 T36_directed \
  T36_random_13 T36_random_37 T36_random_73 T36_direction --through quality
"$C" -B -m scripts.phase16.icl --groups T36
"$C" -B -m scripts.phase16.icl --groups G36 M36
"$C" -B -m scripts.phase16.icl --groups T36_directed T36_random_13 T36_random_37 \
  T36_random_73 T36_direction R36_13 R36_37 R36_73
"$C" -B -m scripts.phase16.selection_support run --name support_002
"$C" -B -m scripts.phase16.selection_correspondence run
"$C" -B -m scripts.phase16.selection_quota run select_quota36_001 --budget 36
"$C" -B -m scripts.phase16.selection_build --run build_quota36_001 \
  --selection quota36 --groups GQ36 TQ36 --through quality
"$C" -B -m scripts.phase16.icl --build build_quota36_001 --groups GQ36 TQ36
"$C" -B -m scripts.phase16.score --scene icl --run localize_001
"$C" -B -m scripts.phase16.selection_quota run select_quota18_001 --budget 18
"$C" -B -m scripts.phase16.selection_build --run build_quota18_001 \
  --selection quota18 --groups GQ18 TQ18 MQ18 --through quality
"$C" -B -m scripts.phase16.icl --run low18_001 --build build_quota18_001 --groups GQ18
"$C" -B -m scripts.phase16.icl --run low18_001 --build build_quota18_001 --groups TQ18 MQ18
"$C" -B -m scripts.phase16.score --scene icl --run low18_001
```

历史 `R36_*` 是整组随机，`T36_random_*` 是替换三站。选点运行在 `choose/{primary,hidden_absent}`，各组分析读 `R/icl/build*/_state`、`_attempts` 的原始回执。发布名单后才按每站唯一高度发放。实际几何、纹理来源和局部对应交叉复核分别在 `support_002`、`support_correspondence_001` 和 `review_icl_surfaces_001`。

**已执行，确认与证据整理。** 开发锁 `1eeb515`、替换名单 `31e9113`、36 配额 `05b620a`、额外提名 `dc0a369`、确认锁 `373ebd2`、18 探针 `56904dc` 均可在该研究分支历史中定位。确认锁 SHA-256 是 `fd18e0601ed0b54fa0dcab45e3e515ad993177c507e2d243164356f40d2e027f`，几何名单见[确认前证据](evidence/room/holdout_geometry.json)。`bash scripts/phase16/confirm.sh new_001` 是原始一次性执行记录，完成后不再重启发放，现有结果只走只读复查。`sealed_verify_002` 复核全部 24 个条件及联合摘要，`review_release_001` 独立核对发放和评分时序。以下为已执行的导出命令，会写出派生表格，普通复算用本节第一组指令。

```bash
"$C" -B -m scripts.phase16.export
python3 -B -m scripts.phase16.export_selection
python3 -B -m scripts.phase16.tables --write
env MPLCONFIGDIR="$R/tools/mpl" "$C" -B -m scripts.phase16.figures
```

**仅供丢失辅助文件时恢复。** [job](../../scripts/phase16/server/job) 与 [preflight.sh](../../scripts/phase16/server/preflight.sh) 是服务器实际两份脚本的逐字节拷贝。前者须置于 R 根下才会将新作业记入相应目录。恢复后以 `cmp` 对照。完整确认已封存，任何缺件优先从已校验副本找回并核对 SHA。仍缺历史原件时按 XV [恢复记录](../phase15/STATUS.md) 定位相同模型或原始包。外部描述子校准和权重恢复按 [VPR 回执](evidence/vpr/README.md) 操作，不向已完成目录覆盖写入。

```bash
test -e "$R/job" || install -m 0755 scripts/phase16/server/job "$R/job"
test -e "$R/preflight.sh" || install -m 0644 scripts/phase16/server/preflight.sh "$R/preflight.sh"
cmp scripts/phase16/server/job "$R/job"
cmp scripts/phase16/server/preflight.sh "$R/preflight.sh"
```

## 故障、修正与影响范围

清单记录的是每次进程是否完成。以下保留 [160 项作业快照](evidence/runs.json)中全部 16 次非零退出，另列复核期发现的问题。下表简称均指 `R/operations` 下的作业 ID。这些退出均已定位并复查，没有删掉查询，也没有把失败进程记为定位无解。

| 未通过或中断 | 原因、修正和回读 |
|---|---|
| history_server_001 | XV 回执绑定原工作树的父路径。在 `fly2twin_phase15_20261229` 的 d42357c 运行 history_server_002，原始输入、z、估计和重复性通过 |
| vpr_pitts30k_download_001、vpr_pitts30k_ranges_002 | 限速，分别主动停止，退出 143、123。复用连续字节，vpr_pitts30k_resume_003 核 206、ETag、长度及 SHA。模型和提取路径不变 |
| room_geometry_holdout_001 | 解释器自检拒绝。切换 C 后 room_geometry_holdout_002 才生成几何名单，尚未发放 RGB |
| room_gallery_verify_001 | 独立射线求交校验器在 g000 像素 (359,344) 得到 1.10788 m，原记录 0.71967 m。校正求交方向约定后用 room_gallery_verify_002 验原图，未改渲染。旧日志在 `room/gallery_verify_001.pending`，另有独立 96 机位复算 |
| selection_freeze_001 | 误将 XV 的 build 清单摘要用于 selector_input。分开核对两份清单，selection_freeze_002 通过后锁名单 |
| selection_t36_gallery_001 | 分发器将数据文件打开记录和版本化名单读取分别登记。修正核验器后 selection_t36_gallery_002 仅复用已核对的一步输入，再建模、重开和生成图库 |
| selection_t36_compare_001 | 原观测清单比交付的 RGB、深度有更多键。按实际发放的两项摘要及 c2w 逐机位比较，selection_t36_compare_002 通过 |
| selection_support_probe_001、selection_support_001 | 前者缺 pxr，加载 U 后 selection_support_probe_002 通过。后者为派生表变量 rows 未定义，修正导出后在新目录 support_002 重做分析 |
| review_cross_001、review_dev_series_001 | 前者把依赖包路径内的子串误认为绝对数据根，改用逐挂载核实与成功打开的真实根目录，review_cross_002 通过。后者将开发的 26 个组误计为 24 个，按开发清单复核 review_dev_series_002 通过。新确认始终 24 组 |
| review_quota_raw_001、review_quota_raw_002 | 首次尝试按作业启动提交 7ff32ba 回读当时尚未提交的选点实现，第二次查新增文件的 Git 参数有误。用实际源码摘要追到 05b620a，review_quota_raw_003 和 review_quota_replay_004 独立重算两档选点与冻结顺序 |
| review_low18_001 | 把局部求解实际用过的机位并集误作完整图库。review_low18_002、review_low18_repeat_003 逐核 749 对和每组 96 个检索机位。便携包另按 `source_index` 绑定所有机位的父图和深度 |
| integrated_tables_001 | 汇总器中局部列表覆盖同名函数。函数改为 station_sources，integrated_tables_002 通过。仅重建派生统计 |

- `sealed_verify_001` 虽然退出 0，但只调用了没有命令行入口的模块，不能证明封存。`sealed_verify_002` 显式调用完整性检查，24 组与原联合摘要一致。时序由 `review_release_001` 和便携复查另验。
- `final_editorial_tables_001` 把案例计数表当作四格表，按表头分开后 `final_editorial_tables_002` 通过。修正正文时间和 Q5 的末位舍入，保留原始精度。`final_editorial_figures_001` 从表重画三图，与发布的 PNG 字节一致。
- `final_editorial_semantics_001/002` 在内存副本中发现，绕过外层文件摘要后，原内容校验会漏过榜尾换位和某些拒绝原因。`red_tail_refusal_001` 新加的四项用例先全部失败。`export_raw_001` 从原件提取[阶段指纹](evidence/bundles/stage_files.json.gz)，覆盖 46 个排序、58 个求解、98 个选择和 98 个评分目录。复算器把所有机位 ID 和分数按匿名输入顺序还原成小端 float32，逐矩阵比对排序前工人输出摘要。逐候选核匹配、深度、RANSAC 与 LM 的计数和拒绝条件，再逐文件与原阶段回执比对。`tests_integrated_002` 共 13 项通过。开发锁、确认锁与盲推断代码均未改变。
- 独立复核者在 acb75ba 的归档中再次执行 `final_reaudit_mutations_001`，错误拒因和末两名交换均被拒绝，恢复后 26 个开发条件完全相同。`final_reaudit_source_001` 核实 1,570 个文件或回执摘要，从排序前的原二进制流独立重排，176,640 项 ID 与得分全部相符。`final_reaudit_docs_001` 按行前缀误取另一张表，限定集中度列后 `final_reaudit_docs_002` 核准全部八项和修正的耗时及 Q5。
- 早期推送 44f44ad 时 SSH 链路中断。先核远端旧提交，再启用连接保活正常重推，已回读远端提交，未强推。末次交付以服务器 `R/STATUS.md` 的 Git SHA 和远端同名分支回读为准。

## 交付复验

`complete_readback_002` 已运行增强版只读脚本，300 次 VERIFIED、0 次 START。物理清单 59 处均匹配，46 份原工人分数流与便携指纹一致。`recheck_augmented_001` 和 `augmented_crosspython_001` 在 Python 3.10、3.11 得到相同的计数与决定。`core_tests_001` 通过 20 项工程测试。`archive_002` 是 acb75ba 干净归档，XV 5 项、XVI 13 项、单帧课例及全部派生表通过。后续包含文档的归档按 `R/review/archive_<编号>.commit` 关联实际版本，日志在 `R/operations/archive_<编号>`。

以下是已执行的服务器导出和只读校验。`--write` 只在首次创建新指纹时使用，现有副本只需 `--verify`。

```bash
"$C" -B -m scripts.phase16.export_raw --write
"$C" -B -m scripts.phase16.export_raw --verify
```

本阶段科学运行已封存。恢复时的下一条命令是 `python3 -B -m scripts.phase16.recheck`，再按需要核服务器输出。不要重发新查询，也不要对旧确认组重新选参。
