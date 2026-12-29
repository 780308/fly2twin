# 第 17 阶段运行与复核索引

[主报告](README.md) · [学习短文](LEARN.md) · [原始协议](protocol.md) · [冻结与变更](evidence/locks/history.json)

两批新查询均已封存、一次解封、独立复核。统一评分后只做独立审计、已见样本的部署回归与计时、导出、分析和交付。请勿再次发放新查询、运行确认评分或按新数据重定阈值。结论见[判定表](evidence/tables/gates.json)，A 的稳定性机会不足，B 的自然严重样本不足，C 两项均未过门。

## 1　无服务器依赖的复核

从研究分支的仓库根执行。前三条依次为整包复核、只看大厅第二批、只看新路线的漏拒。最后一条是正式回归，需包含基点的完整 Git 历史与干净目录。

```bash
python3 -B -m scripts.phase17.recheck
python3 -B -m scripts.phase17.recheck --batch confirm --query new2_01_h018
python3 -B -S -m scripts.phase17.recheck --batch route17 --tag AlexNet_V11_SIFT --query new3_06_h018
bash scripts/phase17/server/validate.sh
```

[完整回归脚本](../../scripts/phase17/server/validate.sh)关闭 PYTHONPATH，实际包括以下命令。未指定 `--batch` 时按批次分别输出所有同名记录，`new2_01_h018` 在 confirm、room17 和 route17 各有一条主条件记录。看到输出里的批次、标签和原检索名次后再比较数值。

```bash
python3 -B -m scripts.phase16.recheck
python3 -B -m unittest -v scripts.phase16.test_portable
python3 -B -m scripts.phase17.recheck
python3 -B -m scripts.phase17.recheck --query new2_01_h018
python3 -B -m unittest -v scripts.phase17.test_portable
git diff --check
git status --short --branch
```

在独立干净检出 `7d4f425` 的 `archive_clean_002`，Python 3.10.12 下以上各项均退出 0。另用 `-S` 禁用 site 包检查旧客厅和新路线的两个单解，重算三组费用，检查整个阶段的补丁并断言无未跟踪文件。交付提交的同脚本复验见服务器 `operations/final_clean_001/`。最终提交号由该目录 `commit` 与 `git rev-parse HEAD` 读取，远端逐项比对结果写入 `$R17/STATUS.md`。

| 检查 | 结果与边界 |
|---|---|
| XVI 回归 | 98 条件、3,920 条查询、15,360 个唯一穷举对，13 项测试通过。启动时 `history_001` 还用[原表断言](../../scripts/phase17/server/regress.sh)核对指定 7 个条件和 4 个漏选 ID |
| XVII 标准库 | 1,600 条条件查询、8,000 个候选位、54,320 条决策、14,938 行汇总，33 项测试通过。含 160 条棋盘格条件查询。11 个直接运行合计 880 个工具与查询签名，重复不计作新样本 |
| 项目内核 | `core_001` 用 C 环境执行 `python -B -m unittest discover -s recon_core/tests -v`，20 项通过 |
| 能重建 | [独立数值实现](../../scripts/phase17/portable.py)校验身份、摘要与候选状态，利用已存位姿及独立真值重算位姿误差，从数值证据取分、定阈值、选解、拒绝、配对、风险、去段、计费与判定。重建值必须与归档相符 |
| 仍要服务器 | 从原图检索、恢复原始匹配并独立重求支持索引、对三角面做射线求交、重算逐像素描述子和生成 PNG/MP4。标准库检查掩码计数、摘要和已存距离，不能凭摘要推回图像和窗口。计时复算只能复核既有采样 |

## 2　工作树、职责和环境

基点 `2a8aa851de645dc465581ddaf7f63a4a444352de` 来自 `research/phase16-localization-retrieval-2026-12-29`，独立树沿用其完整成果。仅提交 `research/phase17-pose-verification-2026-12-29`。原工作树的未提交文件、历史实验目录与 main 未写入。未合并、未强推。以下所有服务器命令都在项目并列工作树执行，`R17` 与运行脚本内部的 `R` 指同一处。

```bash
P=/home/dongxianghong/projects
cd "$P/fly2twin_phase17_20261229"
R17="$P/fly2twin_work/phase17_pose_verification"
source "$R17/env"
export P
git status --short --branch
df -h "$R17"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
```

- 按启动目录实际 `AGENTS.md` 的角色表，决策为 gpt-6.3-astra xhigh，场景与外部组件由两个 gpt-6.2-sol xhigh 实施，独立复核为 gpt-6.2-astra xhigh。原目录 reviewer 配置文件和基点工作树有旧配置，实际采用根目录角色表指定的独立模型。[确认锁](evidence/locks/confirmation.json)登记了角色。主会话负责锁、匿名映射、部署、封存与一次评分。
- [运行环境](../../scripts/phase17/server/env)中 C 为 pgsr_r0、G 为 p1_3dgs，均为 Python 3.11.16、NumPy 1.26.4、OpenCV 4.11.0、SciPy 1.15.3。C 使用 Open3D 0.19.0、USD 25.11、Matplotlib 3.11.2。G 使用 Torch 2.7.0+cu128、torchvision 0.22.0+cu128，沿用 XV 隔离的 Kornia 和 XVI 的权重、NetVLAD 与 hloc 代码，模型和外部库摘要在确认锁。bubblewrap 0.6.1、strace 5.16。未改全局环境。
- RTX PRO 6000 Blackwell GPU 0，共享 97,887 MiB，驱动 580.142。X 沿用 `$P/fly2twin_work/.phase12-gpu0.lock` 串行互斥，锁内再查可用 ≥4,100 MiB，磁盘门 ≥50 GiB。OMP 与 MKL 各 4 线程，OpenBLAS 和 NumExpr 各 1。开发预留每场景 <40 GiB、总量 160 GiB。交付时运行根约 20 GiB，含部署约 12 GiB、历史渲染 3.5 GiB、场景 596 MiB。实际余量看每个运行的回执。
- [启动器](../../scripts/phase17/server/job)为每个作业新建 `operations/ID/`，内有 `command.sh`（首行工作目录）、`start`、`end`、`pid`、`commit`、`status`、`time`、`exit` 和 `log`。审计应一并看提交和当时未提交清单。工人另有父摘要与成功打开清单。使用 `$R17/job` 的名字必须唯一。

## 3　服务器地图和提交链

| 里程碑 | 代码、输入与运行位置（相对 R17） |
|---|---|
| `07b16c1` 开发锁 | 2026-12-29 14:47:28 UTC，[开发清单](evidence/development.json)锁定历史输入、公式、种子、案例与比较。`operations/history_001`、`development_001` |
| `926c8dd` 恢复 | [恢复](../../scripts/phase17/recover.py)与[索引](../../scripts/phase17/support.py)，`pilot_001` 先导 220 对，`restore_001/{dev,confirm,icl}` 3,720 对。大厅各取前五并集，ICL 四个原条件分别取两工具前五 |
| `513374d` 核验 | `controls_002`、`pilot_visual_001`、`pilot_decisions_001`、`visual_001`。先导对齐后展开历史三批，含两次奇偶互换。`old_blind_001` 与 `old_eval_001` 独立封存 |
| `f95f441` 组件和校准 | 14:59:03 UTC，`components/src`、`components/rebuild_002`、`components/receipts`。一次校准 13+6 个正确单解，`tau.json` 的 V-held 为 1.135965431026015，双工具的预锁单工具为 X_InLoc |
| `30356a2`、`8934ad8` 制备与部署 | `scene/new_room_001` 的建图、设计、导出、图库与发放目录。`scene/old_route_001` 复用 ICL。`scene/inputs.json` 是外层清单，`scene/truth` 与各 `release/rgb` 分离 |
| `c9d9989` 确认锁 | 15:02:19 UTC 提交。`scene/logs/release_confirmed_001.*` 于 15:02:42–56 发放。`operations/confirm_run_001` 执行 8 组，耗时 560.76 s。`deploy/` 下 `room17` 和 `route17` 各有 `AlexNet_V11_001/002`、`AlexNet_V00_001`、`NetVLAD_V11_001`，名称用下划线连接 |
| `ee9bf23`、`c8daafa` 复核 | `review/` 对应[历史回执](evidence/review/old_receipts.json)和[新批回执](evidence/review/confirmation_receipts.json)。`old_triggers_001` 为历史 12 个检索条件的 24 个真实触发记录 |
| `6bc592c` 确认结果 | `sealed_001/seal.json` 15:12:57 UTC，SHA-256 `0ef0ad44ebf030e039c9d7ac76231b682710c2dd4a33d254ee9526198feb5c52`。`confirm_eval_001/seal.json` 15:13:00 UTC，`690362d9c80e8201749792b9cf5d16cacb96b5125b0926adaeae7a80ee7134ab` |
| `7d4f425` 分析与交付工具 | `benchmark/`、`deploy/bench_*` 为 26 次专用策略运行。`scene/diagnostics` 是解封后 A/W 数据。`panels_001` 有 9 张案例图。`inspector_001` 有查看器和视频。`inspector_repeat_001/pack` 为独立重建副本 |

[109 条作业快照](evidence/seals/jobs.csv)记录生成清单时已结束的 89 个主作业、20 个场景作业，105 条退出 0，另四条见第 7 节。场景日志中 `forensic_gallery_001`、`icl_existing_reference_sandbox`、`release_negative`、`rosters_and_geometry_replay` 未记录完整进程元数据，缺项按 NA。组件、独立审查、展示与快照后的交付检查另查对应回执及服务器总账，未用文件修改时间冒充实测启动时间。

## 4　启动、复跑和下游接口

### 4.1　只核对已经完成的现场

执行第 2 节的环境块后，以下命令已在交付前验证。前四条实际对应 `deliver_server_001`、`deliver_trials_001`、`default_check_002` 和 `deliver_resume_001`，均退出 0。后两条分别为 `deliver_resume_002/003`，同样退出 0。

```bash
env CUDA_VISIBLE_DEVICES= "$C" -B -m scripts.phase17.server.check
python3 -B -m scripts.phase17.analysis.trials --runtime "$R"
python3 -B -m scripts.phase17.server.defaults
bash -e "$R/operations/bench_icl_B_V_held_001/command.sh"
bash -e "$R/operations/default_icl_001/command.sh"
bash -e "$R/operations/direct_dev_001/command.sh"
```

- [现场审计](../../scripts/phase17/server/check.py)复读 210 个历史父输入及回执、锁定实现和模型、四份封存、80 张查询的授权、三批历史重放与触发、三次旧数据直跑、八次已封存新运行、9 个面板及查看器。授权负控会在日志中产生两行预期的 Git `fatal`，须看授权分支和最终退出码。
- [计时审计](../../scripts/phase17/analysis/trials.py)从原件核查两父作业、26 个子进程、5,200 个候选、1,040 个响应。标准库只重算 Git 中的计时摘要时，分别对 `old`、`old_triggers` 和 `confirmation` 执行 `python3 -B -m scripts.phase17.costs recheck study/phase17/evidence/costs/目录名`。
- [默认配置审计](../../scripts/phase17/server/defaults.py)复读补充的两次已见 ICL 无参数部署，使用盲记录，完全不读取真值。不加方法参数时验证 AlexNet V00 + X + B0，未挂载 τ，无额外工具与核验目录。每次 40 份前五和检索分、200 对原始点摘要、支持、状态与位姿、40 个响应都一致。独立审查另从两次原始支持文件逐行核对了 400 个候选的三套索引。按查询和参考 ID 对齐。数组偏移单独验证属于当次写入顺序。27 次未核验返回、13 次无解。独立进程墙钟 38.91 / 33.43 s。这两次是实现回归，未并入确认、11 次研究直跑或 26 次正式计时。
- 最后三条重新调用原部署命令，真实返回 `VERIFIED`。部署先对父输入、参数、代码、模型、配置和所有产品摘要复验。未完成、损坏或父变更均报错。只有确认未完成的作业才另开新 ID、保留旧目录并复查所有受影响组。不要删除记录绕过检查。重复调用 `job` 的同名目录会直接失败，复核时执行该编号的 `command.sh`。

### 4.2　从原件盲跑

[部署入口](../../scripts/phase17/deploy.py)只需要导出 A、原参考 RGB/z、参考机位与相机清单、查询 RGB 和对应权重。输入 PNG 名称后缀为 `_h018.png`。以下为 `bench_icl_B_V_held_001` 的原参数，在已有目录只复验。如要全新执行旧样本，使用未占用编号，保留 `operations/` 过程日志可用下方短入口。

```bash
H14="$P/fly2twin_work/phase14_robot_view/icl/main_001"
"$C" -B -m scripts.phase17.deploy --run bench_icl_B_V_held_001 \
  --scene "$H14/package/M90/scene" --local "$H14/observe/dev/A_M90/gallery" \
  --cameras "$H14/lists/gallery_low.json" --query "$H14/capture/confirm/data/rgb" \
  --variant V11 --reject
```

下面列的是**已经执行的启动记录**，同名不能再次建档。[短入口](../../scripts/phase17/server/direct)将旧批次展开为上述四个输入，参数从外层发放。最后两条只对已见数据做专用计时。

```bash
"$R/direct" icl default_icl_001
"$R/direct" icl default_icl_002
"$R/direct" dev direct_dev_001 --variant V11 --research
"$R/direct" dev direct_dev_002 --variant V11 --research
"$R/direct" icl direct_icl_net11_001 --descriptor NetVLAD --variant V11 --research
"$R/job" benchmark_dev_001 "$C" -B -m scripts.phase17.benchmark dev
"$R/job" benchmark_icl_001 "$C" -B -m scripts.phase17.benchmark icl
```

| 可独立选择的参数 | 实跑例与行为 |
|---|---|
| 不带方法参数 | `default_icl_001/002`，默认不启用本轮干预 |
| `--strategy B-geo`、`V-base`、`V-common`、`V-held` 或 `InLoc` | `bench_icl_B_geo_001`、`bench_icl_V_base_001` 等，在 V11 下单独测 A。原候选不变 |
| `--reject` | `bench_icl_B_V_held_001`，仅 X 原赢家单解按已锁 V-held 拒绝 |
| `--second compare` 或 `--second fallback` | `bench_icl_C_compare_001`、`bench_icl_C_fallback_001`，分别启动第二工具 |
| `--research` | 两工具各全算五对，再真实按条件调用。记录所有独立策略，交付 `poses.json` 仍为 X 的 B0。须有 40 张。拒绝、第二工具和研究模式互斥，都不能叠加 A |

**下游交接**　读取 `$R/deploy/ID.launch.json` 的 `status=complete`、退出码 0 和产品摘要后再消费 `$R/deploy/ID/poses.json`。`pose` 为米制 OpenCV c2w，`original/final/final_tool` 是原赢家、最终参考和工具。`evidence/score/threshold/rejected/reason` 是证据、原始分值、阈值、主动拒绝与原因。`selection_s/component_s` 是选择与分项时间。程序异常属于失败作业，不能把缺行、半写或非零退出折算为无解。

| status | 允许的处理 |
|---|---|
| `VERIFIED_RETURN` | 可读 `pose`，该策略有可用证据。不能把核验标记当作真值正确 |
| `UNVERIFIED_RETURN` | 仅在允许未核验结果的流程读 `pose`，看原因区分 B0、未触发和证据不足 |
| `NO_POSE` | `pose=null`，没有可用解 |
| `REJECTED` | `pose=null`，即使原候选存在也不得下发 |

例如 `bench_icl_B_V_held_001/poses.json` 的 `confirm1_08_h018` 为 `REJECTED`，`original=g006_h018`，d=1.1759378315319102，原因为 `ABOVE_THRESHOLD`。同一查询只启用 A 的 `bench_icl_V_held_001` 是 `VERIFIED_RETURN`，因为 A 有足够支持却没有拒绝权限。原候选及配对仅供审计，分数不是概率。

### 4.3　历史过程与一次性确认

下列是从原日志提取的启动顺序，供定位实现。已有锁、数据与结果应当保留。下列历史命令以文本记录，不应整段复制执行。确认的 `freeze/run/seal/score` 是一次性过程，不作日常复核命令。原父目录和任务当时的提交看 `operations/ID/command.sh` 与 `commit`，场景侧看 `scene/logs/ID.command` 等。

```text
bash -e "$R/regress.sh"
"$C" -B -m scripts.phase17.freeze
"$C" -B -m scripts.phase17.recover pilot_001 --pilot
"$C" -B -m scripts.phase17.controls controls_002
"$C" -B -m scripts.phase17.verify pilot_001 pilot_visual_001
"$C" -B -m scripts.phase17.pilot
"$C" -B -m scripts.phase17.recover restore_001
```

三个分批渲染的精确参数在 `operations/visual_{dev,confirm,icl}_001/command.sh`，各调用 `scripts.phase17.verify.evaluate`，共 1,544 次有效估计渲染，含棋盘格重求。历史过程接着调用 `scripts.phase17.development` 的 `calibrate`、`decide`、`score`，并在 `old_triggers_001` 实跑条件 SIFT。历史数据均已见。

场景准备与上述过程并行，按 `scripts.phase17.scene --root "$R/scene"` 的 `acquire`、`design room17`、`construct`、`gallery`、`design route17` 和 `scripts.phase17.scene.calibration` 核对素材。完整采集与许可见[来源记录](evidence/scene/SOURCES.md)。确认执行由[控制程序](../../scripts/phase17/confirm.py)绑定命令、摘要、授权提交和封存先后。

```text
"$C" -B -m scripts.phase17.confirm freeze
# 正式锁已独立提交，再调用发放程序
"$C" -B -m scripts.phase17.scene.release --root "$R/scene" \
  --commit c9d998995be0d694faa25c70af320795f1418e87
"$C" -B -m scripts.phase17.confirm run
"$C" -B -m scripts.phase17.confirm seal
"$C" -B -m scripts.phase17.confirm score
```

## 5　外部组件与图证重建

### 5.1　上游最小复现

[构建脚本](../../scripts/phase17/components/build_fixtures.sh)按固定提交获取源码与子模块，仅读取现有依赖头文件。已有 `$R/components/rebuild_002` 与 `receipts/` 记录构建 36.51 s、两个独立测试进程 0.60 和 0.59 s，均退出 0。复现时创建独立空目录，保留原回执和库。

```bash
OUT=$(mktemp -d "$R/components/fixture_replay_XXXXXX") || exit 1
printf '%s\n' "$OUT"
PREFIX="$P/s20_work/vidmap_s20_pilot/environment/vidmap-py310"
scripts/phase17/components/build_fixtures.sh "$OUT" "$PREFIX"
for n in 1 2; do
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$C" -B -m scripts.phase17.components.fixtures \
    --vlfeat-bridge "$OUT/libphase17_vlfeat_inloc.so" \
    --meshloc-tsv "$OUT/meshloc_fixture.tsv" --output "$OUT/fixture_$n.json"
done
```

交付前按上面命令在独立空目录重新构建。`deliver_components_001` 曾因子 shell 缺少 P 在编译前退出，导出变量后 `deliver_components_002` 在 38.42 s 内完成构建和两轮夹具。`deliver_components_compare_001` 验证两轮各 8 组图像、580 个窗口距离、9 组空间计分及分派与冻结值一致，库、桥接、C++ 可执行程序、TSV 均与原件字节相同。

实际编译并直接调用 MeshLoc 的哈希与 ScoreModel。独立移植在可控输入上逐值匹配，另测继承调用分派。InLoc 的 MATLAB 入口未运行，使用其 VLFeat 固定提交的 C 代码与独立评分实现。两项均迁移至同一前五。具体源链接、差异、构建故障和收益在主报告第 6 节与[版本清单](evidence/components/sources.json)。未发布外部源码、扫描、权重或原始场景。

### 5.2　查看器与案例

在服务器本地打开 `$R17/inspector_001/index.html`，保留同目录 `data.js` 与 `assets/`。从“案例直达”选例，切换批次、条件或逐帧查询，点击名次切换估计，点图放大，展开 c2w。真值误差和 A/W 覆盖同屏显示，只用于审查。无解保留原因。先看大厅 `new2_01_h018`，再切到新房间 `new2_07_h018` 的严格退步和新路线 SIFT `new3_06_h018` 的漏拒。

| 检查 | 口径与回执 |
|---|---|
| [完整性](evidence/review/integrity.json) | 200 个主条件查询，另含旧客厅 80 条 NetVLAD 条件和新路线 3 个 SIFT 严重 ID 的 9 条条件，合计 289 条、1,445 个候选、530 次有解渲染、223 张支持掩码和 66 条零解记录 |
| [浏览器](evidence/review/browser.json) | 全新 Firefox 162.0 配置实际打开 file URL，五批、其他条件、无解、比较和放大通过。500 px 宽检查无横向溢出，网络资源 0 |
| [影片](evidence/review/video.json) | `$R17/inspector_001/review.mp4`，H.264、1280×720、575 帧、23.958 s、无音轨，完整解码通过。是六张定位证据卡，未生成运动轨迹 |
| [重复构建](evidence/review/delivery.json) | `inspector_replay_001` 在全新目录重建，包含视频在内的 1,486 个文件摘要逐一相同 |

另由独立复核者将查看器数据与冻结盲记录、真值和覆盖逐项对照，最大数值差 2.84×10⁻¹⁴。解码后核对 530 张 RGB、223 张掩码及 530 张误差图中心，均相符。主报告流程图使用 Firefox 和本地 Mermaid 实际渲染。案例图与数值图生成入口如下，前两条会写入工作树的图或清单，仅在重建副本时使用。下列服务器输出名为本轮已占用的实跑 ID。

```bash
env MPLCONFIGDIR="$R/mpl" "$C" -B -m scripts.phase17.figures
env MPLCONFIGDIR="$R/mpl" "$C" -B -m scripts.phase17.cases panels_001
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$C" -B -m scripts.phase17.inspector.replay inspector_repeat_001 --browser
```

## 6　数值包和独立复核

`study/phase17/evidence/` 的[清单](evidence/inventory.json)覆盖除清单自身外 101 个文件。`blind/*.json.gz` 和 `truth/*.json.gz` 物理分开。[发放](evidence/scene/release.json)、[新批盲封存](evidence/seals/sealed_001.json)、[独立评分封存](evidence/seals/confirm_eval_001.json)按顺序关联。归档有前五、对应索引、状态、位姿、窗数与分量、τ、选择理由及独立标签。用 `gzip.open(..., "rt")` 读取表格或 JSON。日常只用 `recheck`，`--publish` 会写派生表和清单。

| 路径（相对 evidence/tables） | 如何读 |
|---|---|
| `opportunities.csv.gz`、`paired.csv.gz`、`summary.csv.gz` | 条件、每查询每策略、分段与去段。按 batch、tag、query 和 strategy 关联，`subset=all` 看全体。`R` 和 `R_strict` 属于对应策略候选池。`gain/loss/both/neither` 按严格结果对原 B0 配对，常规数另列 |
| `checker.csv.gz`、`contrasts.csv.gz` | 奇偶互换后的支持与位姿变化、各对照增失 ID。主池和重求池不能混计 |
| `risk.csv.gz`、`matched_return.csv.gz`、`severe_events.csv.gz` | 扫描可达返回数、相同或邻近返回数配对、跨条件去重后的严重单解。零分母 NA |
| `cross.csv.gz` | 同机位和各自五选一的差值、解的交并与上限。先区分工具是否有解再看正确性 |
| `assets.csv.gz`、`asset_strata.csv.gz` | 逐帧 Q5/Q20、颜色、支持和 10 m 消融，分路段和同向距离层。真值侧指标不作推断输入 |
| `trials.csv.gz`、`priced.csv.gz` | 已见样本专用进程与按真实触发/分项计时的单位收益。见[字段说明](evidence/costs/FIELDS.md) |

独立代码见[重求与重渲染](../../scripts/phase17/review/replay.py)和[封存后交叉比对](../../scripts/phase17/review/crosscheck.py)。从原始流重做筛选、提升、RANSAC 与 LM，逐项重建支持。单独加载 USD 和图集做全幅核对，另用双精度三角求交查七条分散光线。历史与新批检查分开，原件不用于注入失败。

| 运行 | 实际复核 |
|---|---|
| [old_001](evidence/review/old_001_visual_001.json)、[校准](evidence/review/calibration_001_tau.json)、[半区](evidence/review/checker_001.json) | 25 个条件查询、125 对、375 组支持、37 幅渲染、259 条光线、280 个掩码与分数比较。另复算 19 个校准正例及 130 个半区候选 |
| [confirmed_001](evidence/review/confirmed_001_comparison.json)、[盲侧访问](evidence/review/new_access_001.json)、[独立判定](evidence/review/new_gates_001.json) | 82 个条件查询、410 对、1,230 组支持、85 幅渲染、595 条光线、635 个掩码与分数比较。位姿差 0，射线最大差约 5.89×10⁻⁷ m，打分最大差 2.22×10⁻¹⁶。另检查全部八次盲运行匿名输入 |
| [改名复测](evidence/review/rename_002.json) | 在旧客厅以 CPU AlexNet V11 + SIFT + V-held 对三帧做无真值与伪造真值两次隔离部署，覆盖零、单、多解。更名换序，前五、候选及去掉时间的结果相同 |
| [旧故障副本](evidence/review/faults_001.json)、[新故障副本](evidence/review/new_faults_001.json) | 11+8 项检出，含漏项、重复、前五篡改、拟合索引、相机与深度替换、W 或填色掩码混入、伪造决策、父摘要和封存时序。另有全平查询与真实黑面合成缺证夹具 |

## 7　异常、补救与边界

- `controls_001` 错把图像边缘当成具备完整 3×3 邻域。修正合成断言后 `controls_002` 通过。ICL 的 `design_route17` 初稿近重复，`design_route17_retry_002` 两段交叉，正式 `design_route17_separated_003` 提高段间距。以上均在确认锁前，未接触未见查询图。
- `diagnostics_hall_dev` 首次因诊断父目录不存在失败，建目录后 `diagnostics_first_pass` 通过。`release_negative` 在没有锁文件时预期失败，不能证明身份门有效。`complete_server_001` 和 `deliver_server_001` 已另测错误格式、未知提交、锁前真实提交均拒绝，并验证正式授权和两批 RGB。以上四个非零快照条目已分别处理。
- `components/receipts/inloc_matlab_probe.log` 为 MATLAB 缺失，退出 127，未运行官方 MATLAB 端到端。MeshLoc 初编译补 glog 消费宏，受控聚簇两点跨 343.5 px 格线后改测试点，保留上游哈希。外部方法复现程度以实际调用段为限。
- 独立旧真值复核首次用了不存在的 `angle` 键，改读 `r` 后 `old_truth_002` 完成。计时终端延后收取时显示 143，实际 `benchmark_dev_001`、`benchmark_icl_001` 父作业和 26 个子作业均留下结束记录与退出 0。`audit_benchmarks_001`、`deliver_trials_001` 已逐件复读，无重复发起。
- 补充展示最初按恰好 24 秒断言，实际编码少一帧，按 24 fps 的一帧容差核对解码及卡片，保留 575 帧实数。`archive_clean_001` 因未导出的路径变量在调用检查脚本前退出 127，使用绝对路径的 `archive_clean_002` 通过。文档工具 `docs_qa_001` 误认 cmarkgfm 代码块标记，按实际 `pre lang` 标记读取后的 `docs_qa_002/003` 通过。`docs_qa_004` 将目录链接仅按文件检查，现已直接链接两份复核源码。
- 两次冻结后的确认实现、机位、数据、策略、分母与阈值均未按成绩改动。未增选第二房间，没有以补抽样本追求通过。新房间独立性只覆盖一间合成房间，困难路线使用旧客厅的原资产，含一个空白外围段。未测实机、导航或控制，原静态误放 FAIL 保持。
