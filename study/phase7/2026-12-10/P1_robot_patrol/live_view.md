# 在 TurboVNC 中实时运行 S20 巡航

在服务器的 Isaac Sim 5.0.0 TurboVNC 桌面打开一个终端，粘贴下面这一行。独立的 **Fly2Twin S20 | Live PhysX** 窗口会加载已验收的九楼 Stage，并自动从闭环起点开始。原来的 Isaac Sim 编辑窗口和其中的未保存内容继续保留。

```bash
/workspace/fly2twin_phase7_live_demo_20261210/scripts/phase7/live/launch.sh closed_loop follow
```

也可以在原有 Isaac Sim 的 **Window → Script Editor** 执行下面两行，启动同一个独立窗口。

```python
import subprocess
subprocess.Popen(["/workspace/fly2twin_phase7_live_demo_20261210/scripts/phase7/live/launch.sh", "closed_loop", "follow"], start_new_session=True)
```

- **Follow** 随车观察三维走廊，**Patrol area** 切换到路线区域俯视。路线为青绿色，本轮 PhysX 实轨为洋红色，琥珀色短线标出虚拟 Unknown 边界。跟随相机遇到视线遮挡时会暂用区域镜头。
- 把 `closed_loop` 改为 `dynamic_obstacle`，看障碍在机器人移动后出现、射线命中、停车、代价图更新与重新规划。把它改为 `narrow_measured`，看已验证的真实双侧宽通道转弯；这个用例在另一块可通行区域单独放置。
- 底盘每秒由 CPU PhysX 求解 120 步。画面每 6 个物理步读取同一 Stage 中的求解器位姿。显示速度取决于服务器负载，首次建立 RTX 窗口也可能需要等待。每次显示使用在线求解的轮速、路线、接触和传感日志。
- 跑完后在控制面板查看结果，点 **Run again** 可从同一起点开始一次新运行。结束时可直接关闭 **Fly2Twin S20 | Live PhysX** 窗口。终端打印运行目录，目录中保留 `kit.log` 和每次巡航的 `patrol_*/` 回执。

## 复现部署

在宿主机进入 Phase VII 仓库，用独立目录安装相对 USD 图层、轮式控制器和冻结的实验配置。下例假定 TurboVNC 的 `/workspace` 挂载自同级目录 `../isaac-sim-workspace`。每次用新的目录名。部署后的舞台和配置带 SHA-256 清单。启动器在打开舞台前核对清单。

```bash
scripts/phase7/live/install_bundle.sh \
  ../fly2twin_work/phase7_20261210/p0_s20_001 \
  study/phase7/2026-12-10/P1_robot_patrol/experiment.json \
  ../isaac-sim-workspace/fly2twin_phase7_live_reproduce
```

若仅检查求解器、路线绘制和摄像机变换，可在独立的无 GPU 容器里调用同一入口，附加 `--cpu-check`。此模式不请求 RTX 画面。

```bash
bundle=$(realpath ../isaac-sim-workspace/fly2twin_phase7_live_reproduce)
docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  --mount "type=bind,src=$bundle,dst=/workspace/fly2twin_phase7_live_reproduce" \
  --entrypoint /workspace/fly2twin_phase7_live_reproduce/scripts/phase7/live/launch.sh \
  isaac-sim-5.0.0-turbovnc:local --cpu-check closed_loop follow
```

## 已验证的入口

独立的 TurboVNC 图形窗口完成了动态障碍用例，实时回调覆盖 tick 0–2516 的 421 个相机样本。tick 240 的原生随车图像显示测试障碍、实际命中射线、更新格和新的绕行路线。CPU-only 模式另完整检查了闭环随车和宽通道的区域相机，分别得到 593 和 239 个逐步样本。三次运行的轨迹与接触 CSV 均和正式 P1 结果逐字节相同。桌面验证通过一次性独立启动完成，原有窗口未被接管。查看其他视角可以在启动命令末尾选择 `area`，或在运行中点控制面板的 **Patrol area**。[原生截图](/home/dongxianghong/projects/isaac-sim-workspace/fly2twin_phase7_live_demo_20261210/runs/dynamic_obstacle_gui_UXdqQJl7/patrol_01/native_viewport_smoke.png) · [图形运行回执](/home/dongxianghong/projects/isaac-sim-workspace/fly2twin_phase7_live_demo_20261210/runs/dynamic_obstacle_gui_UXdqQJl7/patrol_01/live_view_receipt.json)
