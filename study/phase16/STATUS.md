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
| 全库与反向 | room/pilot_001、cross_001、dev_001。full_dev_SIFT_repeat_001 原命令命中 8 阶段、重算 0；full_dev_X_verify_001 同样逐项重验。shuffle_001 新进程反序 |
| 外部检索 | external/vpr_d61b642/calibration_001。研究组件校准单列，正式迁移见 dev_001 的 rank/NetVLAD。`dc0a369` 固定唯一额外提名 |
| 客厅 | icl/build_001、build_quota36_001、localize_001、support_002、support_correspondence_001。旧三随机与三站替换随机分开 |
| 独立审查 | [证据](evidence/review/independent) 含相机、几何、掩码、原始图重提、四格、全库、ICL 与外部提取 |
| 权限与确认预检 | authorize_dev_test_002 在 24 个开发条件上通过，拒绝缺组、替换排序、错深度和错名单。确认阶段运行及复核另记 |

