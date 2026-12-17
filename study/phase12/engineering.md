# 工程验收与实测成本

[单命令指南](reproduce.md) · [运行和来源](run.json) · [阶段清单](stages.csv) · [工程回归](replay/run.json) · [资源和成本](costs.json) · [中断与验收修复](audit_notes.md)

## 一次完整运行需要什么

使用研究分支检出和已安装的服务器环境。数据根、输出根以及[软件和固定输入配置](../../scripts/phase12/server.json)之外无需指定旧训练、图集、底包或轨迹。原始输入通过 `rgb.txt`、`depth.txt` 等登记，SHA-256 见[服务器记录](environment.json)。复用的内容为已安装的软件、评价权重、机器人描述和冻结协议。运行会在空的编号目录内创建当前任务的 CUDA 扩展副本和独立 Isaac 缓存。未重装驱动、容器、依赖或权重，不能按全新机器的装机时间解读。

| 实跑 | 墙钟 | 复用和重算 | 实际干预 |
|---|---:|---|---|
| 工程回归 `run_004` | 1,599.674 s | 25 段全部新算，0 段复用 | 无。一次启动，正常退出 |
| 正式 `run_003` C0 | 1,727 s | 先完成 19 段，中断后保留 19 段，重录 H2 并完成剩余 6 段 | 运行中修改验收与展示代码，外层退出 143 后人工调用一次恢复 |
| 正式无变化恢复 | 10.306 s | 25/25 通过摘要验证，执行 0 段 | 无 |
| 同目录追加 C1 | 158.539 s | 复用 23 段，执行 7 个 C1 环节并更新验收和交付 | 无 |
| [验收重开](verification.json) `verify` | 36.046 s | 32/32 阶段命中，另重开模型、USD、物理记录及影片 | 无 |
| 截断恢复副本 | 155.580 s | 28 段复用，4 段执行，训练和仿真均未启动 | 只在独立副本注入故障 |
| 压缩、移位、隔离重开 | 40.217 s | 压缩 17.627 s，解压与逐文件核对 3.888 s，重开 18.702 s | 无 |

`run_003` 的 C0 墙钟以第一条命令启动和恢复结束的 UTC 整秒相减。中断片启动到恢复命令相隔 224 s，其中包括未签收的录制与等待清场，不能精确还原外层收到信号的时刻。原 `attempt.json` 的 `elapsed_seconds` 停留在录制启动点。[独立工程运行清单](replay/stages.csv)可按阶段核对冻结代码。首次集成的 `run_001` 为 5.176 s，`run_002` 首次为 710.464 s，修复后至预检为 154.964 s，均另计。没有同口径的旧全流程耗时。工程变化是省去手工切换阶段目录、指定旧模型和旧底包、替换图集、拼装验收路径的操作。

## 资源口径

- 正式 C0 在共享卡上开始录制时有 4,451 MiB 空闲，最少观测到 97 MiB。运行进程的显存采样峰值为 4,306 MiB。C1 为 3,558 MiB。全卡余量和本任务进程采样分开记录。显存等待计时为 0.0 s。两秒采样存在漏峰可能，正式训练有一段额外进程采样缺失。训练器自身峰值分配 1,974.8 MiB，保留池峰值 2,870 MiB。
- 正式首个 Isaac 试拍 66.11 秒，同配置第二个来源复用软件缓存后 17.58 秒。两个时间包括加载、渲染和收尾，也受宿主负载影响。主机阶段从 GNU time 记录单任务的最大常驻集。容器另采 cgroup 的 `memory.peak`，最高约 11.55 GiB，含文件缓存。
- 按 `du -x -B1` 统计分配字节，缓存和自动归档均计入。正式主链 C0 约 10.40 GiB，包含未签收的原片。完成 C1 后约 11.53 GiB，增量 1.14 GiB，含保留的首版展示目录。工程回归为 9.08 GiB，恢复演练副本为 11.01 GiB。阶段独立产物根共 44.62 GiB，包含固定依赖的副本、集成探针、历史失败记录、正式及工程运行、恢复副本、ZIP 和解压包。未把旧实验或原始 TUM 算入，实测见[成本清单](costs.json)。

工程回归中，本任务的 GPU 进程采样峰值为 4,306 MiB，整卡剩余显存最低 97 MiB。容器 cgroup 峰值约 12.04 GiB，宿主单阶段最大常驻集约 3.67 GiB。工程版首次全量结束后单独核验用时 32.219 s，25 项通过重开与依赖检查。

## 代码检查

在研究分支根目录运行。第一条使用服务器配置指定的 CPU 解释器，数值核心 20 项通过。服务器默认的 `python3` 可运行主入口和第二条 9 项调度、完整性及阈值测试。若直接用默认解释器执行数值核心测试，将因未安装 NumPy 导致导入失败。

```bash
../s20_work/method_baselines/environments/pgsr_r0/bin/python -B -m unittest discover -s recon_core/tests -v
python3 -B -m unittest scripts.phase12.test_recipe scripts.phase12.test_model_audit -v
```

## 怎样核验中断恢复

先完成[主入口的完整运行与验证](reproduce.md)。以下是本轮测试时实际调用的附加命令。复用运行清单时指定已经完成的目录。副本、ZIP 和解压位置每次选择未使用的路径，避免覆盖已验收结果。

```bash
python3 -m scripts.phase12.rehearse /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/run_003 /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/recovery_001
python3 -m scripts.phase12.portable pack /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/run_003 /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/fly2twin_phase12_offline.zip /home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/relocated_001
```

- [恢复演练](recovery.json)把一份独立拷贝的高斯纹理 MP4 截断至 4,096 字节，并把拷贝中的交付文件截断至 2,048 字节。校验在第 21 个有效阶段后按预期拒绝。恢复只执行 `media_C0_H2`、`pair`、`checks`、`delivery`。过期文件留在副本的 `superseded/`。模型文件哈希、修改时间、阶段回执和原目录影片均未改变。恢复的 MP4 与正式文件字节相同。复制、拒绝、恢复、重验的整次演练为 214.133 s。
- [移位解压核查](archive.json)在本机新目录进行。Bubblewrap 隐去原实验卷，仅映射解压目录与需要的软件。逐项重开模型、USD、纹理样本与所有影片，检查完整解码和 PTS。包内 227 个文件，`SHA256SUMS` 列出自身之外的 226 个。在解压根运行 `sha256sum -c SHA256SUMS` 全部通过。
- [离线播放](offline_playback.json)用 Chromium 禁网打开本地文件，390 和 1440 像素宽度均实播三片，检查中间跳转、接近结尾后播完、证据图切换和放大。[三维回读](inspector.json)以本地回环地址打开完整模型，软件 WebGL 在同一位姿由高斯切到初始化点云再切回，两次渲染截图摘要一致。该功能不代替 Isaac 的物理校验。

离线包位于服务器 `/home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/fly2twin_phase12_offline.zip`，共 884,445,399 字节。校验值为 `addb81895c959f882bf5c4f1a1ae2cc043b31a734a83ee38e48c114d4bebb603`。同目录提供校验文件，可运行 `sha256sum -c fly2twin_phase12_offline.zip.sha256`。在线入口仅含 18 个展示文件。大模型和场景仍保存在服务器。

[公开展示](https://780308.github.io/fly2twin/showcase/phase12/)通过 [18 项线上摘要与分段读取检查](online_assets.json)。另以 Chromium 在 390 与 1440 像素宽度分别播放三段影片，核对拖动到中间、跳至片尾播放完成、图像切换和缩放。[查看浏览器结果](online_playback.json)。
