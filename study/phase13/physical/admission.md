# D 路径后置准入

Habitat-GS 按冻结起终点从既有 NavMesh 返回路径。原臂保留全部 `reachable=true` 的原端点路径。后置臂把冻结起终点接回报告的 `waypoints`，重开 A 的 `scene.usda`，对组成场景的静态碰撞三角面执行共同扫掠。半径为 0.134 m，高度为 0.19125 m。物理足迹 `PASS` 准入，`BLOCKED` 与 `UNKNOWN` 分别记录并拒绝准入。`NO_PATH_REPORTED` 表示这次原端点查询未提出路径。`official_waypoints` 只在 Habitat 原始文件中留作吸附诊断。加 0.12071067811865475 m 余量和固定短段均有独立记录。

开发样本 FR3 `s4-04` 与 `s4-13` 提出了 0.396 m 绕行与 0.400 m 直行，实载低障距两条中心线分别为 0.070711 m 和 0.087887 m。FR1 `s1-05` 是只按物理足迹判准入的对照，实载低障距中心线 0.222418 m，物理足迹通过，加余量受阻。ICL `s2-08` 是区分固定短段和绕行的对照，固定段受阻，D 提出的绕行在实载 USD 和独立 OBJ 中均通过物理足迹。三个开发对照及逐条证据可从 [静态评测](README.md) 复核。

## 冻结和双遍复测

[输入清单](admission_inputs.json)固定三场景的原始 D bake 收据、NavMesh、D 可执行文件、原查询、地图和 USD 碰撞层摘要。FR1 使用 `run_002`，并核验 `run_001` 的四项对应物理输入。每场 44 条开发、20 条确认，两遍共 384 次原查询。每遍各场各划分启动一个 `habitat.compare` 进程，以 `--navmesh` 直接重开原 NavMesh，再启动一个 `physical.admission` 进程重开组成 USD。收据核对两边的查询及 NavMesh 摘要。重开的碰撞层摘要和进程 PID 与子进程记录复核。

ICL 开发固定段沿用已签收的独立参考，确认固定段由独立 OBJ 进程重算。两遍各自的全部 D 原候选交给 `physical.reference_paths`，包含被后置臂拒绝的路径。独立正确率的分母是同一遍中具有 `PASS` 或 `BLOCKED` 真值的原候选。`ADMITTED` 对真值 `PASS` 和 `REJECTED_BLOCKED` 对真值 `BLOCKED` 计入正确数。净增为判阻拦下的参考受阻路径减去所有被拒的参考通过路径。`REJECTED_UNKNOWN` 对真值 `BLOCKED` 单列为保护性拒放，该行为不增加正确数。真值 `UNKNOWN` 单列。FR1 和 FR3 的独立分母为零。禁止用同源 USD 把实际接触差异解释成独立真值。

输出默认写入 `physical/admission_001`。`lock.json` 保存代码提交、各锁定文件摘要与运行环境。`jobs.jsonl` 记录启动参数、PID、壁钟耗时、实际退出码和逐任务日志。`pass_01` 和 `pass_02` 各保留原 D 文件、后置准入逐条 JSON 和 CSV，以及额外余量与固定短段结果。`summary.json` 包含原臂、后置臂的计数、两遍每项发生变化的查询 ID、耗时及独立正确率净增。Habitat 的批处理查询耗时来自原收据，后置脚本逐条测量共同扫掠耗时。`conventional` 包含第一遍 D 路径接入后的三场景开发、确认常规复核和公开表。一次执行用新输出目录，原失败和已完成的阶段均保留；重新执行可用 `--out` 给一个新的目录。

## 命令及准备阶段证据

在 Phase XIII 研究树根目录、签收代码和输入清单后运行。

```bash
ROOT=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
PY=/home/dongxianghong/projects/s20_work/method_baselines/environments/pgsr_r0/bin/python
USD=/home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python
export PYTHONPATH="$ROOT/physical/run_001/site:$USD"

"$PY" -B -m unittest scripts.phase13.physical.test_admission -v
"$PY" -B -m scripts.phase13.physical.admission_run --root "$ROOT" --locked-commit "$LOCKED_COMMIT"
```

准备阶段运行了 5 个合成测试，覆盖原端点桥接、两类拒绝准入、吸附路径不纳入、收据摘要校验，以及独立真值计数。五项实际退出 0。另用手写 USD 和合成收据执行 `physical.admission` 正常入口，四条合成查询依次为准入、碰撞受阻拒绝、支撑未知拒绝、无候选。该进程重开 USD 用时 0.077 s，壁钟 0.18 s，峰值 RSS 153,064 KiB，退出 0。证据在 `physical/run_001/admission_probe_001/gate`。准备期间的磁盘可用空间为 214 GiB，正式脚本使用最多 5 个 CPU 核心，保留 50 GiB 磁盘余量。
