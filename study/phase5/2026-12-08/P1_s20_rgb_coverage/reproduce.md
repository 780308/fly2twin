# P1 · 复跑与打开产物

命令从 Phase V 工作树根目录运行。使用已经冻结的 Phase IV 运行 `fly2twin_work/phase4_20261208/s_ablation_01`、S20 原 tar、相机 bundle、历史 PGSR 和同一 Python 环境。复跑目录需取新名字，`--report` 把新报告写在新运行中。源数据库、固定开发集、历史模型和生产记录按只读使用。

```bash
set -euo pipefail
work="$(dirname "$PWD")/fly2twin_work"
run="$work/phase5_20261208/p1_rgb_replay_01"
module="study/phase5/2026-12-08/P1_s20_rgb_coverage"
mkdir "$run"
source "$work/environment/activate.sh"
export PYTHONPATH="$PWD:$work/environment/truck/metrics"

python -u "$module/prepare.py" --run "$run" --report "$run/report" > "$run/prepare.log" 2>&1
bash "$module/run_stage.sh" train A2_s42 "$run"
for arm in A0_s42 A1_s42 A2_s42; do
  bash "$module/run_stage.sh" evaluate "$arm" "$run"
done
python -u "$module/summarize.py" fixed --run "$run" --report "$run/report"
bash "$module/run_stage.sh" walkthrough A2_s42 "$run"
bash "$module/run_stage.sh" decode A2_s42 "$run"
python -u "$module/summarize.py" walkthrough --run "$run" --report "$run/report"
python -u "$module/package.py" --run "$run"
```

实验训练以 512×512、2,000 步、seed 42、完整 SH3 和冻结 40,000 个训练初始点执行，额外 4 帧走空有效深度掩码。GPU 阶段通过原项目共享锁串行，记录启动前后 GPU 进程、利用率、显存、温度、可用磁盘/内存和实际命令。所有 GPU 阶段使用 PyTorch 2.7.0/ CUDA 12.8、gsplat 1.5.3；固定评价的 AlexNet LPIPS 主干与线性权重哈希在每臂的 `fixed/receipt.json`。训练与历史使用相同配置和核心文件；本次沿用已构建的同架构 CUDA 扩展缓存。历史 A0/A1 仅做独立重开评价。seed 43 和 A3 按报告的收益门未启动。

在服务器用浏览器打开 [固定相机本地 HTML](/home/dongxianghong/projects/fly2twin_work/phase5_20261208/p1_rgb_01/review/index.html)，选 955 看停车，选 1050 看近地面。切换证据层可看初始点云投影、camera-z 可视图、Gaussian、透明度及误差。视频也可独立用本地播放器打开。要使用三维查看器和视频精确跳转，在原运行目录的 review 下执行独立服务，再打开终端打印的地址。将参数替换为自己的复跑目录可打开新结果。

```bash
review="$(dirname "$PWD")/fly2twin_work/phase5_20261208/p1_rgb_01/review"
python3 "$review/serve.py" --root "$review" --port 0
```

此服务仅绑定本地回环。交互场景的 `V` 在完整 Gaussian PLY 和融合点云之间切换，`P` 巡航沿本次模型的训练相机。对照 MP4 使用事先固定的历史轨迹。可用硬件 WebGL2 直接打开。复核时可在已有 headless Chromium 环境使用激活后的 Node 22 运行以下命令。该复核在 SwiftShader 上检查浏览器功能及读回，不测硬件 WebGL 性能。

```bash
export P1_BROWSER_TOOLS="$work/progress/.browser"
node "$module/verify_browser.cjs" "$run/review" "$run"
```

模型及运行文件 SHA-256 见 [服务器清单](server_artifacts.sha256)。仓库交付物清单见 [模块清单](artifacts.sha256)。同步漫游处于服务器数据根，Git 记录视频的哈希、规格和完整解码回执。
