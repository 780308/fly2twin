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
