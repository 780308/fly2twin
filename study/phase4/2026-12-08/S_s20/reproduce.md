# outdoor1 复跑

从 Phase IV 工作树根目录运行。新目录读取同级 `fly2twin_work/s20` 的周报工件和回执，保留原运行 `phase4_20261208/s_ablation_01`。如使用另一份工作树，将 `work` 指向同一数据根。`prepare_ablation.py` 会重读 RGB、深度、PGSR 教师模型、生产回执和受保护划分的原始路径及 SHA-256。

```bash
set -euo pipefail
work="$(dirname "$PWD")/fly2twin_work"
module="study/phase4/2026-12-08/S_s20"
run="$work/phase4_20261208/s_ablation_replay_01"
report="$run/report"
mkdir -p "$report/figures"
source "$work/environment/activate.sh"
export PYTHONPATH="$PWD"

python -u "$module/prepare_ablation.py" freeze --work "$work" --run "$run" --report "$report" 2>&1 | tee "$run/freeze.log"
python -u "$module/prepare_ablation.py" fuse --work "$work" --run "$run" --report "$report" 2>&1 | tee "$run/fusion.log"
python -u "$module/trace_pixel.py" --run "$run" --report "$report" 2>&1 | tee "$run/pixel_trace.log"
python -m unittest discover -s recon_core/tests -v > "$run/core_tests.log" 2>&1

bash "$module/run_gpu_stage.sh" train S55 "$run" "$report"
bash "$module/run_gpu_stage.sh" train S80 "$run" "$report"
bash "$module/run_gpu_stage.sh" evaluate S55 "$run"
bash "$module/run_gpu_stage.sh" evaluate S80 "$run"
python -u "$module/summarize_ablation.py" fixed --run "$run" --report "$report"

bash "$module/run_gpu_stage.sh" walkthrough S55 "$run"
bash "$module/run_gpu_stage.sh" walkthrough S80 "$run"
bash "$module/run_gpu_stage.sh" decode S55 "$run"
bash "$module/run_gpu_stage.sh" decode S80 "$run"
python -u "$module/summarize_ablation.py" walkthrough --run "$run" --report "$report"
```

训练、重开评价和轨迹渲染均通过共享 `environment/continuation/gpu.lock`，单个阶段结束后即释放。解码阶段只使用 CPU。两组数值设置为 Python 3.11 环境中的 PyTorch 2.7.0 CUDA 12.8、gsplat 1.5.3、seed 42、512²、黑背景、颜色 SH3、固定相机、关闭回访、40,000 个初始点和 2,000 次更新。本轮从 S55 固定评价之后复用 `run/torch_extensions` 的 sm_120 构建产物，新运行首次调用可能需一次 JIT 编译。LPIPS 通过本机 TorchMetrics 1.7.4 的 AlexNet 权重计算，其主干和线性权重 SHA 记录在评价回执。FFmpeg 从历史视频环境读取，版本和实际使用参数保存在漫游回执。

每臂的 `process/*.status` 记录执行命令、UTC 起止和退出码，`*.log` 保存原始标准流，GPU 查询记录型号、UUID、驱动、显存和温度。训练回执附逐优化器更新计数、逐步 RGB 顺序、增密事件、训练视角有效深度像素和完整配置。重开流程直接读取 `export/gaussians.ply` 和相机文件，独立进程可再验证可用性。对照视频在各自 `walkthrough/walkthrough.mp4`，解码回执可核验完整帧数和编码。

`summarize_ablation.py walkthrough` 还将已完整解码检查的两路并排为 `paired_walkthrough.mp4`。在同一工作树根目录运行 `sha256sum -c "$module/artifacts.sha256"` 可复验原运行和本工作树轻量产物。
