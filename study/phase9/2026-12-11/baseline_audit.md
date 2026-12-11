# 起点核验

2026-12-11 从项目根运行 `git fetch --all --tags`。本地 main 与当时 origin/main 均为 `2be342d9a6422910815f97c75352b26640d04d73`。从该提交新建计划指定研究分支。仓库原有未跟踪的 IDE 设置和各阶段计划原样保留。主机 RTX PRO 6000 Blackwell 总显存 97887 MiB，首次资源快照占用 92794 MiB，温度 28°C，可用磁盘 416 GiB。实验按单卡串行安排，未终止其他任务。角色定义核对为决策 gpt-6.2-astra/xhigh、实施和复核 gpt-6.2-sol/high。

从 Phase VIII 正式目录重新计算离线 ZIP、展示清单 64/64、场景包内清单 16/16、单独场景层 7/7、完整 TSDF 以及原生录像 PNG 1670/1670 的 SHA-256。原生 PNG 的序号与每四个物理 tick 一次的采样相符，最后为 tick 6676。ZIP 为 98395139 字节，SHA-256 `cc5a5179a1bd8cb867c49e4434d6857c9cb6a140ac07cb82987b9f3fbf76efe0`。TSDF 为 345681 顶点、601282 三角面，SHA-256 `d458d60651ba3684fec98a2b730be7d0d0c3ab7833905f431fc682937401de9c`。[本轮校验目录](../../../../fly2twin_work/phase9_20261211/baseline_001/) · [第八阶段正式回执](../../phase8/physics_validation.json)

P0 使用历史 survey 的 362/91 冻结相机，P1 重读 1360 个原始深度时间戳。P2 分别读取九楼高、低激励原始窗。P3 从 outdoor1 B01 的 RGB、RTK、Livox 与 IMU 检验 S80 的同次采集身份。各项分别保留训练量、验证分母和物理量纲。
