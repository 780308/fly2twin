# W1 · 固定 512×288 延长 Gaussian 优化

同一次训练保持相机、视角访问顺序、40,000 个初始点和全部损失，独立重开 2k、8k、15k 三个完整 SH3 PLY。共同 512 测试栅格 22 视角平均 PSNR **24.106 → 25.729 → 25.970 dB**，P10 **22.086 → 23.696 → 23.911 dB**，LPIPS **0.2254 → 0.1412 → 0.1196**。15k 比 8k 多花 60.64 秒，512 栅格 PSNR 再升 0.241 dB，LPIPS 再降 0.0216。原生 1024 测试栅格上这一步继续改善 SSIM 和 LPIPS，平均 PSNR 下降 0.019 dB。 [数据与成本](fixed_view_summary.csv) · [逐视角与排名](all_reopened_views.csv) · [步数曲线，细线为 P10/P90](../figures/w1-fixed-view-curves.png)

## 调度

- 均值初始 LR 为 \(1.6\times10^{-4}\times1.1=1.76\times10^{-4}\)。前 2k 保留历史每步乘 \(\gamma=0.01^{1/2000}\) 的规则，之后固定为 2k 达到的 \(1.76\times10^{-6}\)。其他参数组沿用历史固定 Adam LR。若以默认调度直接上调总步数，均值衰减、SH 和增密时刻均会从第一步发生变化。
- SH 间隔 66 个零基 step，在第 67、133、199 次更新首次启用第 1、2、3 阶。增密、剪枝、opacity reset 阈值沿用历史。实测 161 次增密/剪枝调用，第 201、401、601、801 次更新后 opacity reset，最后一次增密在第 997 次更新。六个 Gaussian Adam 参数组执行完整 15,000 个优化器调用。
- 本轮前 2,000 个访问顺序等于按 M7 源码重建的序列，逐图访问次数与历史数组一致。首步 RGB、深度与总损失逐字段一致。三检查点均有 669,540 个 Gaussian，历史 2k 有 662,865 个。 [训练适配与审计](../train_windsor.py) · [历史训练回执](../../../../phase2/2026-12-01/M7_raw_video/asset_receipts/train_stats.json)

| 训练步数 | 512 测试 PSNR / SSIM / LPIPS | 1024 测试 PSNR / SSIM / LPIPS | 512 测试 2623 PSNR | 优化秒 |
|---:|---:|---:|---:|---:|
| 2,000 | 24.106 / .7701 / .2254 | 23.051 / .6646 / .4270 | 25.210 | 20.11 |
| 8,000 | 25.729 / .8119 / .1412 | 23.993 / .7003 / .3285 | 26.360 | 71.78 |
| 15,000 | 25.970 / .8217 / .1196 | 23.975 / .7068 / .2946 | 26.650 | 132.42 |

PSNR、SSIM、AlexNet LPIPS 基于全画面浮点像素，SSIM 只保留距画边 5 像素以上的中心。所有模型在两组原生相机栅格重新光栅化。训练峰值 GPU 分配和保留为 0.999 和 1.510 GiB。设备为 NVIDIA RTX PRO 6000 Blackwell，UUID `GPU-5a792e18-40f8-49ab-96c5-7bddf4a77dba`。 [正式训练、资源和重开日志](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w1_windsor_512_s42_r2)

历史 2k 的 2623 为 **19.426 dB**，同调度本轮前缀为 **25.210 dB**。本轮延长训练的 2623 改善是同轨迹内 **+1.440 dB**。直接从历史产物计算到新 15k 的差值包含前缀复现偏差。 [配对比较](../W2_resolution/paired_summary.csv)

第一次启动 `w1_windsor_512_s42` 在视频身份检查退出 1。任务书哈希漏写一个 `c`，实测视频 SHA-256 `577496bcc26d2558b230faa479db9119b1cddf7452d91cf6eeddcf375241a302` 与 Phase II 原记录一致。修正后用 `w1_windsor_512_s42_r2` 正式训练。VGGT-1B 权重来自冻结深度缓存，已重新核验本机权重文件 SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。 [首次失败回执](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w1_windsor_512_s42/train-resource.json)

## 复跑

在仓库根目录使用单卡历史锁与已验证环境，每次使用新运行名。

```bash
source scripts/truck/env.sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=6 MKL_NUM_THREADS=2
wbase=study/phase4/2026-12-08/W_windsor
wrun="$FLY2TWIN_WORK/phase4_20261208/w1_repeat"
python -B -u "$wbase/train_windsor.py" schedule "$wrun" --width 512 --seed 42
python -B -u "$wbase/reopen_windsor.py" run "$wrun" --steps 2000 8000 15000
python -B -u "$wbase/reopen_windsor.py" video "$wrun" --steps 2000 8000 15000
```

GPU 准入的空闲显存是 97,227 MiB，训练最低空闲 95,211 MiB、峰值温度 41°C，训练进程总墙钟 135.44 秒。三份完整 PLY 各 **166,047,451 字节**，从文件读取并上传到 CUDA 的时间在 **0.480–0.483 秒**。这些时间单列于 CSV，排除固定视角评分与视频编码。 [资源各阶段回执](stage_resources.csv)

## 历史入口复跑

原始 Phase II 完整 PLY 用本轮程序独立重开后，512 栅格 22 个视角的 PSNR、SSIM 与当时记录逐数字相同。另从未修改的 M7 训练入口按历史 2k 运行一次，并对它的完整 PLY 做双栅格重开。历史入口复跑验证了初始点索引、训练配置、调度和逐图访问次数一致。训练 19.86 秒，输出拓扑及误差仍变化。

| 512 同格 | PSNR / SSIM / LPIPS | 2623 PSNR | 其余 21 帧相对历史平均 PSNR Δ | Gaussian |
|---|---:|---:|---:|---:|
| 历史原件独立重开 | 23.8440 / .76356 / .23432 | 19.4264 | 0.00000 | 662,865 |
| 本轮 15k 的 2k 前缀 | 24.1063 / .77007 / .22535 | 25.2100 | −0.00058 | 669,540 |
| 原 M7 入口严格 2k | 23.4936 / .75491 / .24577 | 18.4941 | −0.32261 | 657,782 |

历史同一 PLY 的读出完全一致，三次训练 PLY 的拓扑和 2623 大幅差异仍待定位。2623 从 18.49 到 25.21 dB 的跨度超过本轮同轨迹内前缀到 15k 的提高，单帧历史差值的解释受这一复现波动影响。历史 2k 与严格复跑的固定数据证据，以及原入口、统一 LPIPS 的分布、P10/P90 和尾部差值分别留档。 [原入口实跑回执](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w_m7_strict_replay/historical-comparison-controls.json) · [原 PLY 重开](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w_m7_reopen/evaluation/ply-512/quality.json) · [严格复跑代码](../replay_m7.py) · [逐帧配对](../W2_resolution/paired_per_view.csv)

2623 的两份历史入口输出都可见右上方跨越地面和树线的大范围模糊颜色块，严格复跑中该块更接近筒仓上沿。同调度新增 2k 前缀已经清除了这一大块遮蔽，继续至 15k 的改善则较细。 [同画面三份 2k 与 15k](../figures/w1-2623-2k-variability.jpg)

## 三份检查点实际漫游

三份 512 检查点均独立重开完整 PLY，在相同的 640×360 相机轨迹生成 720 帧 H.264 文件。720 个姿态、内参、锚点、插值和偏移数组均与历史相同。2k → 8k → 15k 的侧移段低 alpha 像素均值为 **0.05480% → 0.01576% → 0.000952%**。同期采集段相邻 RGB MAE 的 P90 从 **0.05105 → 0.05147 → 0.05163**，低透明像素改善的同时，真实镜头运动及更充分的纹理仍可以增加相邻帧差。统计排除了历史路径在 24 秒切到中段的那个剪辑点。 [漫游逐段指标与各视频绝对路径](../W2_resolution/route_continuity.csv) · [主候选路线截图](../figures/w3-route-comparison.jpg)

## Seed 43 的追加轨迹与资源异常

W2 的正式 seed 43 双分辨率结果保留原样。为满足冻结协议中的 512 同轨 2k／8k／15k，对 seed 43 另建独立运行。原始 W2 512 模型的 15k 终点继续作为 W2 对照，这样同比分辨率时两边沿用原冻结试验。

第一次补快照的运行 `w1_windsor_512_s43_steps` 产生了三个完整 PLY 及 22×2 栅格的真实结果。它的父监控进程最终收到 SIGTERM，退出 143。训练子进程在独立进程组继续跑到 15,000，GNU time 记子进程退出码 0，实际丢失约 16 秒 GPU 资源采样。父进程退出时释放了 flock，W3 的 GPU 读回于北京时间 **09:17:59–09:18:01** 持锁约 2 秒，与尚未退出的训练子进程重叠。保留训练、读回和异常原证据供敏感性检查，正式步数结论使用独占重做的 `w1_windsor_512_s43_steps_clean`。 [异常训练与可重建资源回执](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w1_windsor_512_s43_steps/train-resource.json) · [敏感性曲线](../figures/w1-seed43-sensitivity-curves.png)

| 有短重叠的敏感性运行 | 512 PSNR / SSIM / LPIPS | 1024 PSNR / SSIM / LPIPS |
|---:|---:|---:|
| 2k | 23.8773 / .76234 / .23577 | 22.8169 / .65862 / .43483 |
| 8k | 25.4767 / .80709 / .15146 | 23.8625 / .69660 / .33437 |
| 15k | 25.8876 / .81904 / .12791 | 23.9670 / .70527 / .29967 |

敏感性 15k 相对 W2 原 seed 43 的 512 终点，512 与 1024 栅格的平均 PSNR 分别差 **+0.192 / +0.191 dB**，2623 分别差 **+0.074 / +0.040 dB**。Gaussian 数为 **639,129 / 650,285**。这些差异包含复跑波动和这次资源异常，因果无法分离。

正式追加运行用同一 Python 进程持有 GPU flock 并执行 Gaussian 优化，资源采样线程不拥有锁。独立的实际中途核查观察到 PID **1364060** 同时持项目共享锁 FD 3 和唯一 CUDA 计算上下文。 [训练期间锁与 GPU 同 PID 回执](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w1_windsor_512_s43_steps_clean/locked-during-training.txt) · [同寿命锁入口](../run_exclusive_windsor.py) · [复跑控制与拓扑](seed43_replay_controls.json)

## Seed 43 的正式独占对照

| 正式 seed 43 步数 | 512 PSNR / SSIM / LPIPS | 1024 PSNR / SSIM / LPIPS | 512 栅格的最差 PSNR | 512 栅格的 2623 PSNR |
|---:|---:|---:|---:|---:|
| 2k | 23.1394 / .73835 / .27470 | 22.1689 / .64211 / .46544 | 16.492 | 22.092 |
| 8k | 25.2407 / .80308 / .15580 | 23.6906 / .69367 / .34148 | 21.881 | 25.780 |
| 15k | 25.7291 / .81676 / .12984 | 23.8673 / .70384 / .30373 | 23.003 | 26.135 |

正式 seed 43 优化至 15k 用 138.43 秒，完整流程墙钟 139.77 秒，所用 GPU 峰值分配 0.963 GiB、保留 1.447 GiB，实测最高 46°C。335 个采样连续覆盖至结束前约 0.30 秒，训练返回 0。三个检查点均有 644,772 个 Gaussian，独立完整 PLY 评分和漫游均完成。与原 W2 同种子 512 外观训练相比，终点相机、初始化张量、15000 次帧访问、各图深度有效像素与计划增密事件一致。实际拓扑不同。两者 512 栅格的平均 PSNR 仅差 **+0.033 dB**、LPIPS 差 **+.00416**，最差图 PSNR **19.521 → 23.003 dB**。 [独占训练资源回执](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w1_windsor_512_s43_steps_clean/train-resource.json) · [同轨曲线](../figures/w1-seed43-fixed-view-curves.png) · [终点控制与拓扑](seed43_replay_controls.json)

延长至 15k 在两个正式种子的 512 栅格均改善全部 22 张 PSNR 与 LPIPS。Seed 43 在 512、1024 测试栅格的平均变化为 **+2.590 / +1.698 dB** 和 **−.14486 / −.16171 LPIPS**。1024 测试栅格的 8k 至 15k，seed 43 仅 16/22 张 PSNR 改善，LPIPS 仍为 22/22 改善。路线方面，该 seed 43 复跑的三个检查点都在 7.125–7.167 秒附近出现瞬时异常，最大相邻 RGB MAE 依次为 **.16515、.12488、.15350**。增加训练更新可以改善静态评分，实际路线仍需独立复核。 [双栅格逐帧数据](all_reopened_views.csv) · [同路线实际 MP4 与统计](../W2_resolution/route_continuity.csv)

用同一进程持锁的复跑入口可在新路径重建三个检查点。

```bash
source scripts/truck/env.sh
wbase=study/phase4/2026-12-08/W_windsor
wrun="$FLY2TWIN_WORK/phase4_20261208/w1_seed43_repeat"
python -B -u "$wbase/run_exclusive_windsor.py" "$wrun"
python -B -u "$wbase/reopen_windsor.py" run "$wrun" --steps 2000 8000 15000
python -B -u "$wbase/reopen_windsor.py" video "$wrun" --steps 2000 8000 15000
```
