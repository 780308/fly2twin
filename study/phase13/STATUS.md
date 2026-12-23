# Phase XIII 进度与续接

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
