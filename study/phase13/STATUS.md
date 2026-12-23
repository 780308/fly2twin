# Phase XIII 进度与续接

**本轮实验与独立复核已结束。** 结论见[验收表](README.md)。下文按北京时间保留当时状态，早期的待办应结合后续条目阅读。仅复查可先执行 `python3 -B -m scripts.phase13.lesson pixel`。无待恢复的训练或仿真。

2026-12-23 18:34 北京时间启动。研究树 `/home/dongxianghong/projects/fly2twin_phase13_20261223`，从 `55a545b54e3a56cea9b88915226819f26c8ac7fc` 建立 `research/phase13-real2sim-assets-2026-12-23`。原树有五处跟踪改动和未跟踪计划等文件，保持不动。以原树当前约定分工，决策 gpt-6.3-astra xhigh，实施 gpt-6.2-sol xhigh，独立复核按原树 AGENTS.md 的 gpt-6.2-astra xhigh。发布只针对本轮分支。

在仓库根执行，以下路径均相对 `W=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim`。运行清单见 [runs.json](runs.json)。复接先读各 run 的 status.json、logs 和 state，核实 PID、开始时钟、容器和锁再恢复。故障保留首条错误和旧目录。

| 编号 | 状态与证据 | 学习节点 | 下一步 |
|---|---|---|---|
| ops/preflight_001 | 本地树、依赖和设备已查，host.log；首次远端列表成功，第二次 HTTPS 握手失败，重试并另核对推送端 | 01 | 协议冻结，核验原始数据，隔离构建 |
| fr3/input_001、icl/input_001、icl/reference_001 | 公共来源检查中，几何真值单独存放 | 01、02 | 仅预检索引和标定 |
| vr、habitat | 本地 VR-Robo 固定 0d519b5，Habitat-GS 本地仅文档，独立环境取证 | 03、04 | 先查出处与依赖，再跑功能 |

首批命令在研究树执行。第一条读原协议和服务器，第二条启动 A 之前须冻结协议。

```bash
export W=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
python3 -m scripts.phase12 preflight --raw ../fly2twin_work/phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room --root "$W/fr1"
python3 -m scripts.phase13 run --scene fr1 --route A --root "$W"
```

## 18:47　首批接线

- `fr1/run_001` 空目录，进程 1984524。代码起点 45e9815 及工作区改动，随后入 72474b1。survey、navigation、layout、A、dry、queries 全部退出 0。相机、几何、UV、图集、地图、碰撞、轨迹、刚体和接触 9 项与 run_003 字节一致。独立重开 1986230 退出 0。追加 onboard 生成 602 个矩阵与 9 帧。各项原始签收见 logs 和 [小表](evidence/fr1_pilot.json)。[01](learn/01_pipeline.md) 和 [02](learn/02_coordinates.md) 的两条轻量练习已执行。
- `vr/preflight_001` 自制四模型通过七项官方渲染；`habitat/run_001` 完成 scene64 和 fr1 开发 44 个点对。开发结果与源码由各自模块单列。原始端点共同合法 9/44；吸附可改变语义。
- 已核对 HTTPS 重试和 SSH 推送端两个列表。仓库归属 780308，GitHub 权限 push。旧远端仅 main、gh-pages 和 Phase IX 研究分支。
- 下一步在冻结相机与物理配置后另跑正式空目录，执行 `python3 -m scripts.phase13 run --scene fr1 --route ABC`。新房间先完成输入隔离与轴向校准。

## 19:09　正式照片资产、独立几何与传感器

- fr1/run_002（1994240）空目录，启动至 A 重开与首帧 62.748 s，机载相机 74.627 s。1995526 训练 H2 571.257 s，换 B 再跑。2000607 配对通过。fr1/run_001 因模型调查模块兼容扩展重新构建，初始输出仍在 superseded/1798023921681067886-resume。两次及正式场景的 10 项 [字节复核](evidence/fr1_repeat.json) 一致。物理只计一例。
- fr3/run_001（1997840）启动至 A 72.924 s，2,485 对有效观测，地图可见 1,919 对，训练 362。动捕 +Z、实测地面定向，重力大小假设 9.81 m/s²，原始加速度表只有表头。规划可用直段仅 0.250 m。2001023 因物理 CLI 更新，verify 拒用旧 queries；2001152 仅重签 queries，旧新路径 SHA 相同。2001237 A 独立重开通过。icl/run_001 分两次命令 9.468 s 及 41.253 s 完成，规划 1.414 m，A 独立重开通过。两场均未驾驶。
- vr/fr1_001 官方改动后组件新 PLY 已回放 602/602，habitat/run_001 已在三个空间接入 D，且新 fr1 PLY t0412、t0440、复位读取成功。physical/run_001 独立 ICL 参考曾遗漏非三角面，后发现官方 OBJ 与 POV 的 X 轴关系，按同名几何确认后通过原校验。见 [练习 05](learn/05_evaluation.md)、[复盘 06](learn/06_case_study.md)。
- fr1 图库和查询首次检查把旧表中的开发行都当训练行，2002768 在 poses_dev 拒绝。改按 training 列过滤，保留 362 张。下一次已完成正式 20 张及 A/B 各 602 帧，motion_C 在启动前被 VR GPU 互斥锁拒绝。等对方退出后用原参数恢复，没有同时启动两个渲染器。下一条为 python3 -m scripts.phase13 resume "$W/fr3/run_001" --route ABC --through dev_C。确认段仍封存。

## 19:19　第一轮对照签收

- fr1/run_002 定位 20/20 三路相同。fr3/run_001 于 19:09:19 开始训练，外层会话 24948 收到退出码 143，最后日志 34,700 步，阶段没有结束回执。19:13:39 主/子进程及锁均消失。保留 ops/fr3_train_interrupted_001 和原日志。1798024435826381900-resume 从 34,500 步恢复；30k/50k 核心源码哈希一致，学习率末端保持、总访问 50,000。恢复和 dev_C 命令退出 0。所有实测以现场日志为准。
- fr3 40 张开发查询仅 14 张有匹配参考；A 10/40、B 12/40、C 12/40。VR 复算两房间均无首位翻转。独立打乱的像素进程和校验步骤见 [05](learn/05_evaluation.md)，逐段读取审计见 [inputs.json](evidence/inputs.json)。两次训练跟踪都纳入，新的两房间未发现留出 RGB 或深度用于构建。fr1 的协议特例明确保留。
- vr/fr1_sync_001 的两次在线同步调用有实际回执，使用同刻刚体，物理轨迹未变化。观测不参与控制。第一次阶段性推送至 faa2e5a 与远端实值相符，运行中下一个本地提交已生成，末尾自动比较与最新 HEAD 未相同；后续固定校验待推 SHA。

## 19:21　确认前物理摘要勘误

规则和程序在 5c26707 锁定，fr3 视觉确认于随后开始。物理准入首次预检运行 0.12 s 退出 1（physical/admission_001.wrapper.log），任何原始 D、准入或独立确认进程都未启动。ICL grid_sha256 手抄遗漏 985，只含 61 字符。依据原始 navigation 签收、冻结 queries/paths.json 中 construction_map_sha256 以及现存 .npz 三方逐字相同的摘要恢复为 64 位。三场现有摘要已重读验证。只修正这一字段，原候选、程序、划分和判据保持 5c26707。

## 19:22–19:42　确认、恢复、可视证据和独立重读

- `fr3/run_001` 确认主进程 2009026 用时 39.563 s，首位 A/B/C 为 34/35/37，分母均为 40。`ops/vr_scores_001` 另启评分进程，原四臂结果相同。`ops/report_001` 和 `ops/shuffle_001` 导出 [逐例、像素支持与置乱检查](visual/README.md)，已核对正式 CSV 逐字节一致。[第 5 章](learn/05_evaluation.md) 增加仅依赖标准库的检索练习。
- `physical/admission_001` 41 个子进程退出 0。全部 192 个原查询各重开两遍，D 几何和准入零翻转。独立 ICL 开发 6/6、确认 5/5 无净增。`habitat/diagnostic_001` 记录 Recast 高度场，重烘的网格和查询仍与原件相同。`fr3/ray_case_001` 复现 82615，`ops/figures_002` 出图，见 [第 6 章](learn/06_case_study.md)。
- `fr3/recovery_001` 只对副本中自己的评分子进程做中断，先拒绝未完成签收，再从原父产物恢复。下游参数改变只重算两个评分阶段。[恢复证据](evidence/recovery.json)。主机 fr1、fr3 的 A 和 ABC 以及 ICL A 均完成 verify。
- `fr1/film_001` 和 `fr1/film_share_001` 母片与轻量版各全解码 602 帧。`review/run_001` 独立重开 USD、原始动捕和排序、深度及画质分母、物理轨迹、接触、片中时钟和练习。`s4-13` 无安全余量相交 46.11 mm，t0412 的 C 期望 z 不能替代网格首交。[补充实测像素](learn/02_coordinates.md)。
- 本轮首次大包推送中断时对照远端仍为 faa2e5a，按提交分开重推，先 5d954c1，随后 2266ce9，远端逐一复核。下一步用 `python3 -m scripts.phase13.lesson retrieval` 复查分母，汇总成本、可复跑环境和交付材料。

## 19:45–19:54　补充轮驱和首次低机位原始证据

- `5ae8ade` 事后登记新场景自动路线，仅用原守卫。`physical/wheel_001` 驾驶进程 fr3 2014473、ICL 2014792 退出 0。实际 0.236749 和 1.401120 m。两次都停在原容差内，零非支撑碰撞、零保护停车。原正式交付回执仍是静态。fr3 四个额外 D 候选均未满足原地图预检查，零模拟步。`physical/low_views_001` 完成 fr3 B/C 重开及 ICL OBJ 对照，`vr/fr3_wheel_001` 重开九帧。`physical/visibility_001` 重投构建深度，见 [低处观测](physical/exploration.md)。
- `review/run_002` 指出角度遥测中的 `wheel_travel_rad` 是最大读数减最小读数。fr1 `paired_physics` 的 `shaft_travel_rad` 同样如此。三处均有 4π 回卷，故这两个初版字段仅能解释为读数范围，不能用作累计角位移。这不改变从底盘世界位置重算的里程。保留原证据，下一步解缠和轮速积分交叉核查，独立复开两条新路线。只更新 fr1 受影响的配对检查与机载回放。

## 19:55–20:00　角度修正、独立复开和数据迁移

- `51ded01` 修正周期读数，保留极差、解缠位移、累计绝对转角和速度积分。`ops/shaft_refresh_001` 先验证旧签收确被拒绝，再用 `1798026917427540173-resume` 重算且仅重算 paired_physics 与 motion_A/B/C。训练 PLY、dry 回执、轨迹与检索报告摘要不变。两遍机载 RGB、深度各 1,806 个文件逐字节一致。新日志耗时不同，影片仍源自初次回放。
- `physical/wheel_002` 的两条路线、刚体、接触、相机及像素与初版一致。独立复查 `review/run_002` 重算 2,783 个新物理时刻的净距，另算 171,800 个低机位点在 362 张构建图下的深度投票，验证三种容差。已更新学习 [03](learn/03_vr_robo.md)、[04](learn/04_habitat_gs.md)、[06](learn/06_case_study.md)。原保护不允许执行争议 D 候选，`physical/oriented_001` 只做几何检查。
- `3fb9ff1` 后用 `ops/cold_001` 原压缩包离线核验、换路径重新解压。`ops/cold_001/runs/{fr3,icl,fr1}/run_001` 均从空目录重建 A 并另进程重开，首包 97.630、47.070、63.106 s，零构建阶段缓存命中。[46 项选定产物](evidence/cold.json) 全部与正式包逐字节一致。未重训高斯。下一步运行 `python3 -m scripts.phase13.ledger`、归并成本、文档和独立交付复核。

## 20:02–20:17　成本、组件、离线读数

- 研究分支已核对至 `0da52ba`。`ops/costs_001` 汇总[成本](cost.md)、原始时间差、训练中断下界和[传感器延迟](evidence/latency.csv)。`73ceb59` 收录两项外部接入与补充阅读。固定版 MILo 的导出脚本在 milo 子目录，已逐一查询补充卡代码路径。
- `ops/replay_001` 使用签收影像，导出 100 份同机位对照、12 组深度抽样和三场 192 个端点对。`ops/browser_001` 的跨文件像素访问被拒，`ops/browser_002` 改由测试驱动读屏，断网的双视口和播放检查均通过。[查看练习](replay/README.md)。
- 复核者在 `review/run_003` 独立重算三项形状侵入见证、s4-13 保持航向的间距、冷构建选件与计时。故[第 6 章](learn/06_case_study.md)已明确区分圆柱足迹和有向车体。最终手册、仓库链接和独立验收复核继续进行。

## 20:18–20:36　正式核验、迁移和文档复测

- `93394c9` 已在研究分支核对。`ops/final_verify_001` 重新签查两场 A 与 ABC、合成 A，5 条均成功，重新按日志核对 27 个读取跟踪文件。[38 次主入口运行](runs.json)涵盖预期的拒绝及失败。`ops/tests_001` 两组 20+25 个测试及五个随库练习均通过。`ops/mermaid_001` 在本机浏览器渲染了 5 张[流程图](../../docs/pipeline/phase13_pipeline.md)与 6 张[学习图](learn/README.md)。
- `ops/assets_001` 抽取模型、布局、虚拟摄像机和轮驱摘要。`ops/package_001` 封装后检查读取依赖，发现少了 H2 身份和相机表，保留该版。`ops/package_002` 加齐身份、相机与 A/B 试拍证据，36 组 6,479 条记录逐一校验。`ops/relocate_001` 遮蔽原卷后 7 包 9 个独立进程检查全部成功，[取回与重开](artifacts.md)。
- `ops/reproduce_001` 使用复跑页命令重做三场预检、单包验证与重开，重新生成逐例、运动、视觉汇总、冷批对照、离线数据和来源清单，与版本内文件逐字节一致。工作目录约 33 GiB，分区余量约 198 GiB。已更新[工程证据](engineering.md)、[研究取舍](research.md)和[学习路线](learn/README.md)。下一步复核首页、命令、离线交付、链接与远端。

## 20:36–20:46　完整研究页、复跑与第四轮独立检查

- 远端研究分支已核对至 `91159c4`。中文[首页](README.md)、[手册](reproduce.md)及[复核记录](review.md)已补齐。`ops/manual_001` 从手册提取并执行第 6 节，重新评分和完整编码，确认段 CSV、查看器数据、MP4 与分支内文件逐字节相同，两组共 45 个测试再次通过。
- `review/run_004` 独立从原始文件重算首页分母和七份归档，直接核对 104 个 tar 成员及九个迁移回执。第一次链接扫描时复核页还未生成。补齐后再次扫描 477 个本地引用和 7 个锚点，解码全部 100 张 WebP，均通过。
- 根据复核者建议，`ops/handout_001` 将每一个已核验 tar 与来源、变更和校验信息合为[可单独取回的 ZIP](evidence/bundles.json)。A/B 的五个包均附 ROBOTIS 上游许可全文。回读七个 ZIP 所有成员并从复制的 fr3_A 外包再次完成隔离重开。
- `ops/receipts_001` 初次收录 269 条辅助记录，补取四个有向几何进程的真实退出码后 `ops/receipts_002` 纳入前次汇总任务。[索引](evidence/operations.json)计 270 条，611 个文件。主清单新增原件摘要索引。下一步验证便携阅读包和最终远端。

## 20:47–20:56　离线阅读、公开引用和发布核对

- `ops/receipts_003` 只清理两个封装脚本的尾随空行后，独立生成七份 ZIP 逐份对比，SHA-256 全部相同。随库 [辅助快照](evidence/operations.json) 增加第二次索引的日志，共 271 条进程回执、618 份文件。此后的阅读包与发布记录见 [runs.json](runs.json) 的 `final.release`。远端研究页已核对至 `3835d69`。
- `ops/book_001` 在新目录验证五条练习和交互页。扩大到所有 HTML 后，`ops/bookcheck_001` 碰到早期源码模板引用未随包交付的历史媒体。改为只取当前流程直接引用的旧代码和必要原件。`ops/book_002` 测试选择器对全角空格匹配失败，按可访问名称规范化空白后 `ops/bookcheck_002` 双端通过。`ops/book_003` 增加移动端原图大小展示和滚动检查，再跑 36 页与 5 个练习，全部通过。阅读包是 Git 快照，完整实验仍需服务器原始输入和运行环境。
- `ops/links_001` 对 72 个外部引用分组。31 个固定源文件或目录从本地精确版本读取，另查 GitHub 文件和分支，行号均在文件内。其他站点去重后 23 个页面或文件地址 HEAD 返回 200。`ops/fragments_001` 查证两个网页锚点，机器人目录 API 请求失败，`ops/fragments_002` 直接访问固定版网页 200，核实三组网格路径。Apache 文本与 URDF 的 Git 对象与上游一致。
- [研究结论](README.md)保持 A 默认、C 可选、B 与 D 对照，D 准入只提示。新房间不能支持低视点定位或长程实机安全结论。最终快照的生成与解压检查保存至 `ops/book_release_001`，取回方式见[阅读包手册](replay/README.md)，远端每次核对以 `ops/preflight_001/remote_<提交前七位>.txt` 为据。
