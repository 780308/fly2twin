# 查看、重建与核验

从 Phase VI 工作树根目录运行。默认使用同级 fly2twin_work/environment/native/bin/python、已有 Isaac Sim 5.0.0 CPU Kit 镜像和项目所用 FFmpeg。大文件随服务器归档。无远程训练依赖。完整流程用一个新目录，读入 Phase II/V 原始射线和米制碰撞场景，再生成平地基准、两景路线、微坡、防护正控、在线感知、视频，并逐套重开。

```bash
scripts/phase6/reproduce.sh ../fly2twin_work/phase6_20261208/reproduce_local_01
```

只查看已签收结果，打开本地 HTML 即可。平地页可切换 24 个实际执行，视频展示各类代表重复。两景视频逐例覆盖整段仿真时间，以 2 倍速回放。左图是地图与状态轨迹，右图可旋转实测点云和底盘简图。时间、轮速和接触读数来自 120 Hz CSV；交互页面为 10 Hz 取样，视频以物理回读绘制。右上运行号和页底链接可追回 USD、完整轨迹、指标与视频。[平地](../../../../fly2twin_work/phase6_20261208/p0_view_02/index.html) · [九楼 L1](../../../../fly2twin_work/phase6_20261208/p1_view_02/index.html) · [TUM L1](../../../../fly2twin_work/phase6_20261208/p2_view_02/index.html) · [九楼 L2](../../../../fly2twin_work/phase6_20261208/p1_l2_view_02/index.html)

只重开放在服务器上的一组场景，无须回到建图阶段。下面的命令在无网络、无 GPU 的新容器中运行同一套控制器。它只读挂载交付包，输出目录必须未使用。

```bash
work=../fly2twin_work/phase6_20261208
DYNAMICS_CASE=closed_loop scripts/phase6/dynamics/run.sh replay "$work/s20_check_01" "$work/p1_exec_01/replay.json"
python3 scripts/phase6/dynamics/verify_replay.py "$work/p1_exec_01" "$work/s20_check_01"
```

在交付工作树核验 Git 轻量文件和服务器重件。第二项清单以本阶段重件根目录为基准。历史原包、两场景源 PLY、USD 与 µs/ns 时间证据在各自输入审计内另有指纹。需要重新读取具体渲染或实测轨迹时可从登记表定位。

```bash
sha256sum -c study/phase6/2026-12-08/artifacts.sha256 --quiet
receipt=$(realpath study/phase6/2026-12-08/server_artifacts.sha256)
(cd ../fly2twin_work/phase6_20261208 && sha256sum -c "$receipt" --quiet)
```

基础数值单测 20 项通过。回归套件使用现有 Node 24.22.1 和项目 Python；首次命令拾取系统 Node 12，旧查看器的模块测试未通过。选用支持该测试语法的本地 Node 重新运行，151 通过，1 项缺 office_gs_02 本地参考窗口跳过。[原始数据与环境](baseline_audit.md) · [实验登记](experiment_registry.csv)
