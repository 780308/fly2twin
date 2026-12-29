# 计时字段和统计口径

`old/samples.json.gz` 收录三个旧数据运行的分段回执、逐对匹配和拟合、逐候选渲染和评分、逐查询检索、实际触发及文件大小。样本附服务器来源文件的 SHA-256。`old/summary.json` 展开各批和逐查询的分项。服务器仍保留完整回执、命令、模型、跟踪和输出。

在仓库根运行以下命令复算汇总，系统 Python 3.10 即可。

```bash
python3 -B -m scripts.phase17.costs recheck study/phase17/evidence/costs/old
```

从服务器原回执重建样本。使用新输出目录可保留已有证据副本。

```bash
R17=/home/dongxianghong/projects/fly2twin_work/phase17_pose_verification
python3 -B -m scripts.phase17.costs collect \
  --output study/phase17/evidence/costs/old \
  "$R17/deploy/direct_dev_001" "$R17/deploy/direct_dev_002" \
  "$R17/deploy/direct_icl_net11_001"
```

- `launch_wall_s` 取启动回执的隔离进程墙钟，覆盖批内实际执行。它含本轮 `--research` 图库生成、两工具全算、多种核验、两次触发及产物写出。`worker_wall_s` 取隔离进程的内部墙钟。父进程的事前数据摘要与事后封存摘要均在已记录的 launch 计时区间外。相同 40 帧的大厅重复采用原顺序重放、独立进程、现有系统页缓存。
- 图库生成、全库描述子构建、模型加载、检索矩阵与排序、匹配、深度提升及 PnP、重渲染、共享评分与 InLoc 额外评分均有独立字段。检索矩阵按查询均摊，AlexNet 编码按模型原有 8 帧批次均摊。NetVLAD 计入逐帧预处理和编码。AlexNet 自检及输入输出开销仍进入检索阶段真实墙钟。视觉 `shared_score` 覆盖 V 系列共享描述子和掩码构造，比较组耗时覆盖组里执行的多种遮罩；距离截取消融重新评分部分单列，重复引用的记录只计一次。
- 逐帧分项按实际匿名映射重组，是已计时运算的分项和。批首加载、锁等待、读写和隔离启动保留在对应的批次墙钟，各工序的秒数采用包含关系，避免内外计时叠加。在线单策略逐帧端到端延迟需要专用运行的外层逐帧计时。
- 配对预热样本排除实际执行顺序的第一对。SIFT 的特征缓存按查询和参考两侧分别记账，另报双侧均命中和任一侧首次计算的分布。检索预热去掉 AlexNet 的首个 8 帧批或 NetVLAD 的首帧。每候选渲染、共享打分、InLoc 和每个比较组均单列首项，再报其余项中位数和线性插值 P95。逐查询分项的统计分母来自实际进入该工序的查询。
- 全算阶段和实际触发各有一份独立的匹配、求解、耗时和候选账。`fallback` 只给 X 无解的查询再配五对，`compare` 只给 X 有解的查询再配赢家机位一对。只有同机位两工具各自解出位姿才进入两视图渲染。触发墙钟含这一轮的重复读取和启动。净收益由配对效果表和这里的实际新增墙钟联合计算。
- 内存取已测工人的最大 RSS，与 CUDA 匹配器的张量已分配和预留峰值分列。缓存字节是封存产物的逻辑大小，含各图库版本和研究渲染缓存。整机并发 RSS、显存和运行中磁盘峰值需另有连续采样。专用运行另有连续采样，见下。

## 确认批与历史触发

`confirmation/` 覆盖确认锁的八条 `--research` 命令。生成时逐条核对了实际 CLI、启动回执和盲工人结果，且确认锁哈希、封存哈希和评分解封顺序一致。重复运行保留成本波动，统计样本数按原场景和路线口径。`old_triggers/` 汇总三个旧数据批次的 12 个检索条件、24 个触发回执。每个 SIFT 调用逐对核对旧 X 的原赢家或无解查询的原前五。跨检索条件累加只表示运行工作量，同一查询会重复出现。`returned_by_tool` 记录工具返回，正确性另由独立评分决定。

```bash
R17=/home/dongxianghong/projects/fly2twin_work/phase17_pose_verification
python3 -B -m scripts.phase17.costs collect-confirmation \
  --runtime "$R17" --lock study/phase17/evidence/locks/confirmation.json \
  --output study/phase17/evidence/costs/confirmation
python3 -B -m scripts.phase17.costs collect-old-triggers \
  --root "$R17/old_triggers_001" --output study/phase17/evidence/costs/old_triggers
python3 -B -m scripts.phase17.costs recheck study/phase17/evidence/costs/confirmation
python3 -B -m scripts.phase17.costs recheck study/phase17/evidence/costs/old_triggers
```

## 专用策略与计费

- `dedicated_dev.json` 和 `dedicated_icl.json` 各含两轮单策略数据。第一轮正序、第二轮逆序，均为新进程及独立空输出目录。计时没有清除系统页缓存。每轮 B0 作同批参照。对应的 [trials.csv.gz](../tables/trials.csv.gz) 收录 26 行。外层 `total_s` 含父进程建子进程、核对输入及归档。内层 `cold_s` 对应 launch 包裹的隔离子进程，含图库重建和模型启动。`worker_s` 在工人内部计时。相互嵌套的时间不能相加。
- `peak_summed_rss_mib` 和 `peak_allocated_disk_mib` 取约 200 ms 一次的观测最大值。父子进程 RSS 可能重复计共享内存，短峰可能漏采。CUDA 字段是匹配进程内 PyTorch 分配和预留峰值。GPU 共享，首轮与次轮的差不能都归给策略。
- `med_component_s` 和 `p95_component_s` 来自交付字段 `component_s`，每帧计检索、匹配、筛选、PnP、记录到该帧的全距离渲染和打分，以及选解的分项和，40 帧按最近秩取 P95。它不能度量请求到响应的全链时延。详情中的 `first`、`warm` 按工序真实顺序划分，有自己的分母和线性插值 P95。
- [priced.csv.gz](../tables/priced.csv.gz) 的三个计时范围必须分读。`actual_trigger_wall` 是完成实际第二工具调用的墙钟，`occupied_cells_only` 只累计几何计分，`open_plus_preprocess_plus_render_and_score` 按相同检索条件中所有 X 有效估计，累计场景重开与光线、全批 40 张共享查询预处理、重渲染和对应评分。V 计共享评分，InLoc 计其专有评分。共用预处理包含两套查询准备，未计入沙箱启动、写盘、组间比较与选解。三种计时范围均有明确分母，不能充当单策略独占耗时。所有每净增一帧的秒数仅在对应净增为正时给出，且收益均相对于同批同检索条件的 X B0。
- `scripts.phase17.recheck` 同时检查 `samples.json.gz`、分项汇总和派生表。服务器可另用 `python3 -B -m scripts.phase17.analysis.trials --runtime "$R17"` 重读 26 个原件、26 个子作业和两个父作业的回执，并把 5,200 个候选、1,040 个下游响应逐条核对到归档。
