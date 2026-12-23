# Phase XIII　VR-Robo 运行账

代码和模块出处固定在 `0d519b534158b5abff9246bd3f35a2747f926576`，服务器已有 checkout 干净，现场 `git ls-remote origin` 的 HEAD 与 `refs/heads/main` 都返回该提交。使用服务器已有 `pgsr_r0` 的 Python 3.11.16、PyTorch 2.7.0+cu128、Open3D、PyTorch3D、Plyfile，CUDA 12.8.93 取自 `p1_3dgs`。仅在本轮专有目录安装 Python 补充依赖和编译 VR-Robo CUDA。官方 README 基线为 Python 3.8、PyTorch 2.1.2、CUDA 11.8。L2 在 Blackwell `sm_120` 上选用现场 CUDA，复现的对象为官方渲染功能。 [固定提交的官方安装说明](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/README.md)

公开仓库根 `LICENSE` 为 MIT。`diff-plane-rasterization` 带 Inria/MPII 研究与评估用途许可，`simple-knn` 源码亦带 Graphdeco 非商业研究和评估声明。研究分支只保存本轮脚本、补丁、补丁对应的许可副本及轻量对照图。官方 Drive 样例独立于源码，下载未成功，未核得样例资产的独立再分发许可。论文 arXiv v3 标注 CC BY 4.0，学习页仅链接论文图。 [仓库许可](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/LICENSE) [原始光栅器许可副本](../../../scripts/phase13/vr/VR_ROBO_RASTERIZER_LICENSE.md) [论文 v3](https://arxiv.org/html/2502.01536v3)

Freiburg1 Room 的现场对照图由本轮照片网格、Gaussian 纹理网格和直接高斯模型渲染。数据源是 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard、Daniel Cremers 发布的 TUM RGB-D SLAM Dataset and Benchmark。官方现行下载站说明未另注明的数据许可为 CC BY 4.0。 [TUM 数据许可](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 层级与采用范围

| 层级 | 状态 | 实际证据 |
|---|---|---|
| L1 代码走读 | PASS | 上游和本地同提交。逐步追踪 `play_gs.py`、`gs_image_feature`、`GSRenderer`、CUDA 投影，见 [学习页](../learn/03_vr_robo.md)。 |
| L2 官方功能 | PASS，程序生成输入 | 官方 `GSRenderer`、各高斯相似变换与裁道具逻辑以及未修改的官方 CUDA 实现输出 7/7 帧。替换最后的网络发送为进程内捕获。锚点与平移、偏航、返回平均灰阶差 12.31、35.88、0。三个道具各有独立贡献。 |
| L3 相机与高斯适配 | 工程探针 PASS | 迁移复用官方 `GaussianModel.load_ply`、`MiniCam`、偏移投影和 RGB 光栅入口。CUDA 裁剪对齐本轮相机。程序探针默认与放宽裁剪各 5/5 帧，最大解析投影误差 0.0154 px。 |
| L3 历史接口接线 | PASS，历史资产 | `run_003` 完整 SH3 PLY 1,497,712 个高斯，将原机位的 640×480 校准按像素中心约定缩到 320×240。重开输入的三个开发机位 `extra_005`、`extra_017`、`extra_028`，3/3 输出非空。CPU 重开核对 SHA、逐帧 4×4 投影及尺寸，最大矩阵投影误差 0.000021 px。 |
| L3 本轮 PhysX 机载 | PASS，离线迁移 | `vr/fr1_001` 用 `fr1/run_002` 新训练的 1,497,745 个 SH3 高斯和同次物理轮驱的 602 个机载机位输出 602/602 RGB。每帧 CPU 重开，9 帧 pilot 与全量冷启动输出 SHA 逐帧相同。A/B/C 的 9 帧 pilot 可配对。 |
| L3 本轮固定机位 | PASS | `c_gallery` 96/96、`c_dev` 20/20。两批均 CPU 重开并逐机位核对 local gsplat 的像素。任务指标由主实验按冻结查询单列。 |
| 本轮 fr3 固定机位 | PASS | 新训练 PLY 583,574 个 SH3 高斯。96/96 图库、40/40 开发视图和 40/40 冻结确认视图分别重开。四路逐一配对，验证了非居中主点。 |
| 仿真步进同步观察 | 两次同步 PASS | `vr/fr1_sync_001` 在真实 CPU PhysX 的 tick 412、440 阻塞等待 GPU RGB。双方日志和完整轨迹通过复核，回执解码图像与同一离线帧逐像素相同。 |

`camera_clip.patch` 只调整官方 CUDA 近远裁剪逻辑。前台 RGB 入口关闭 plane 和深度法线输出，保留官方颜色路径。非中心 `K`、近远范围和每帧刚体是在适配器解析，并均写入可核对清单。采用 L3 作为 C 路离线外观接口的依据是投影和裁剪实测。任务收益由地点检索和相同机位的后续指标判断。策略控制、机器人真实部署、论文的重建训练路线、环境随机化和光照泛化均未实施。同步取图的试验状态另列。

## 本轮轮驱迁移

![TUM Freiburg1 Room 同时刻实际物理位姿驱动的 A/B/C 机载图](fr1_pilot_ABC.png)

图中 A 是照片纹理网格，B 是高斯纹理网格，C 是复用 B 与本轮训练共享的 SH3 高斯做直接渲染。两行分别为 tick 412、440（3.433、3.667 s），使用同一底盘状态、固定机载外参、`640×480` 标定和 0.05–10 m 裁剪，光学相机中心的世界 `z` 约为 0.180 m。A/B 各保留网格的空洞，C 覆盖部分原黑缺口，桌沿和桌底出现明显拖影。9 帧相对 C 的 A、B 平均绝对灰阶差为 52.60、51.74 DN，可量化渲染路线的分歧。任务优劣用独立参考位置与实拍图查询评价，不能从两路画面的相似程度推断。

训练 PLY 摘要 `8a71db72e0211909595ffce1689729bfbabb54c242fb7b1d5453acb3841cc711`。`vr/fr1_001/c_views/render_manifest.json` 记录逐帧 c2w、w2c、GPU 投影矩阵、相机焦距与主点、PNG 摘要以及成本。`c_verify_views.json` 重开 602/602 RGB、零全黑帧、最大实际投影矩阵误差 0.0000373 px。`pilot_vs_full_repeat.json` 核对独立启动的 9 个重复机位 SHA 一致。另有 `paired_pilot_ABC.json` 和同机位图。底盘轨迹、刚体状态和相机清单在 `fr1/run_001`、`fr1/run_002` 各项 SHA 一致，仿真来源依 `run_002` 登记。

## 本轮完整 A/B/C 与两种高斯光栅器

`paired_motion_all.json` 的 602 个机位都通过三组逐帧复核，按同一 `id`、`tick`、图像尺寸、`K`、`c2w` 和时间配对。相对 VR-Robo 的全序列 RGB MAE 分别为 A 52.528 DN、B 51.993 DN、同一高斯的 local gsplat 0.0322 DN；在 `t0412` 与 `t0440` 两种高斯的差仅 0.0563、0.0504 DN。两种光栅器在同一模型上都产生了两个低机位的拖影，单独归因于 VR-Robo 迁移缺少依据。两个独立后端的固定机位配对也完整，96 个图库视图和 20 个开发视图的平均 RGB MAE 为 0.0248 和 0.0243 DN。上述差异是整数 RGB 的数值距离，使用共同视点的真实查询结果单独判断粗定位收益。

## Freiburg3：非居中相机校准

`vr/fr3_001` 读取本轮 `fr3/run_001` 新训练 SH3 PLY，SHA `5d63d947b8d9563f2b932c48ed558c9f6bde15c61d1ad8bc4d04e4595e16c672`。相机分辨率 640×480，焦距 `535.4 / 539.2 px`，主点 `(320.1, 247.6)`，清单声明整数像素中心和 0.05–10 m 裁剪。CPU 独立重开图库 96/96、开发 40/40，每批的 GPU 实际矩阵相对解析投影最大误差为 0.0000973、0.0000701 px。逐帧 `paired_gallery.json`、`paired_dev.json` 连接 A/B/VR-Robo/local gsplat，同机位四路均完整。A 与直渲高斯的 RGB MAE 为 27.665 / 31.270 DN，B 为 26.489 / 30.022 DN，同一高斯用两种不同光栅器输出则为 0.0299 / 0.0460 DN。

方案在 `5c26707` 冻结后，使用同一 PLY、同一官方光栅器和冻结相机清单 `poses_confirm/views.json` 输出确认集 `c_confirm`。清单 SHA 为 `65d39309a719d3b4a6f190c14ba3f04e2c165e4e81467557647f3739a1eadd66`。CPU 重开 40/40，实际 GPU 投影矩阵相对解析投影最大误差 0.0000864 px，零全黑帧。`paired_confirm.json` 中 A、B、local gsplat 各与 VR-Robo 配对 40/40。同一批机位的 RGB MAE 分别为 36.5977、36.1904 和 0.02347 DN。确认集渲染命令耗时 7.857 s，40 张 PNG 共 13,826,196 B。

## 探针与正式观察成本

同一张 RTX PRO 6000 Blackwell。每次启动前现场可用 4,425 MiB。下表首帧和热分位数用 GPU 同步后取到 CPU RGB 的时间，PNG 编码单列在逐帧账。显存按 PyTorch 分配器峰值预留，CUDA 上下文和其他进程另计。首次调度、依赖编译、模型加载、每帧渲染是不同口径。

| 产物 | 输入与尺寸 | 首帧 | 热样本，中位 / P95 | PyTorch 峰值预留 |
|---|---|---:|---:|---:|
| `l2_official_fixture_render` | 程序四组，320×180 | 130.59 ms | 6，3.24 / 153.74 ms | 26 MiB |
| `camera_clip_normal` | 4 个高斯，160×100 | 233.51 ms | 4，0.98 / 1.36 ms | 22 MiB |
| `camera_clip_wide` | 4 个高斯，160×100 | 226.14 ms | 4，0.97 / 1.35 ms | 22 MiB |
| `phase12_wiring` | 1,497,712 个高斯，320×240 | 221.11 ms | 2，3.50 / 4.07 ms | 946 MiB |
| `fr1_001/c_pilot` | 1,497,745 个高斯，640×480 | 222.80 ms | 8，4.51 / 4.63 ms | 946 MiB |
| `fr1_001/c_views` | 1,497,745 个高斯，640×480 | 218.39 ms | 601，4.00 / 4.55 ms | 946 MiB |
| `fr3_001/c_gallery` | 583,574 个高斯，640×480 | 225.11 ms | 95，2.57 / 3.47 ms | 952 MiB |
| `fr3_001/c_dev` | 583,574 个高斯，640×480 | 226.52 ms | 39，2.37 / 2.75 ms | 618 MiB |
| `fr3_001/c_confirm` | 583,574 个高斯，640×480 | 224.53 ms | 39，2.80 / 3.20 ms | 924 MiB |

L2 初始化 0.584 s，Python 进程内端到端 2.863 s。历史接线输入审计 0.732 s、导入 1.752 s、模型加载和 CUDA 初始化 1.362 s，PNG 共 308,118 B。上游与 L3 光栅器 CPU 编译各用 53.47、54.11 s，编译开始时间有重叠。测试的模型和机位不同，表中时间可追踪渲染成本，跨路线性能比较使用共同分辨率和共同机位。

正式 C 全批命令至首次 CPU RGB 4.290 s，至完成 63.608 s。单独保留首帧并另外跳过五次预热观测，余下 596 帧的观测 P50 为 3.997 ms、P95 为 4.500 ms，对应 `vr/fr1_001/latency_after_warmup.json`。输入审计 0.788 s、导入 1.848 s、模型加载和 CUDA 初始化 1.307 s。PNG 编码与写入的中位为 84.91 ms，602 张 PNG 总计 175,290,501 B。该批复用本轮训练和首轮环境，独立完成观测回放。相同 9 个 pilot 的 B 网格取图在 CPU 首次 7.196 s、8 个热样本中位 53.79 ms，首帧含网格射线场景的首次求交。设备路径不同。

## 失败与恢复证据

服务器运行根为 `/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/vr`。下表引用 `preflight_001/logs/`，每项的 `.json` 有命令、父子 PID、开始/结束时间和退出码，`.log` 保存输出。

| 问题 | 首个证据 | 恢复或结果 |
|---|---|---|
| 官方 Drive 公开下载失败 | `official_demo_public_http`，HTTP 404、退出 22 | `official_demo_gdown` 首次缺 `bs4`。装入补充依赖后，`official_demo_gdown_retry` 仍无法取得公开链接。需要作者提供有效样例入口才可验证官方资产。 |
| 现场 PGSR 已有同名 CUDA 扩展 | `environment` 比对 `forward.cu` 等源文件摘要不同 | 重编本地 VR-Robo 检出的两个 CUDA 版本，按实际模块路径及二进制摘要核对。 |
| CUDA 12.8 编译 `simple-knn` 首次失败 | `build_official_simple_knn`，`FLT_MAX` 未声明、退出 1 | 同一源文件传 `NVCC_PREPEND_FLAGS=-include cfloat` 后 `build_simple_knn_cfloat` 成功。本轮渲染只载入已有 PLY，近邻搜索仅为导入依赖。 |
| `e3nn` 导入缺 `opt_einsum` | `import_official_cpu`，退出 1 | 补入隔离目录后 `import_official_full_cpu` 成功。最新调用通过实际 CUDA 场景复验。 |
| 冷准备脚本解引用环境的 Python 链接，导入时丢失 `pytorch3d` | `prepare_replay`，三个扩展建成后 `import-clipped` 退出 1 | 改为调用 `pgsr_r0/bin/python` 入口，保留其环境前缀，在新目录冷复验成功，`prepare_replay_retry` 退出 0，耗时 201.56 s。 |
| 官方近裁 0.2 m，远面未参与裁剪 | 原始 `cuda_rasterizer/auxiliary.h` 的 `in_frustum` | L3 保留单一裁剪补丁，默认与宽范围探针实际见绿 0/214、蓝 0/87 像素对照。按高斯中心裁剪。 [上游裁剪函数](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/submodules/diff-plane-rasterization/cuda_rasterizer/auxiliary.h#L139) |

## 两次仿真步进内的同步观察

在专用运行目录内复制 CPU PhysX 的 dry 入口，只在 `LongPatrol.advance` 返回后于 tick 412、440 等待 RGB。进程收到回执才能开始下一物理步。宿主进程从只读请求获得当次 `xyzw` 底盘状态，按冻结机载外参和 `K` 重算相机，写入独立的只读回执挂载。容器继续以 `--network none` 运行且不可见 GPU。测试脚本核对原始 JSON 摘要、RGB SHA 与解码、照片像素差、完整轨迹/刚体/接触文件 SHA 和停车守门，并验证请求、渲染完成、确认收图、下一步的单调时钟顺序。该方案只检验同步消费观测，控制器沿用同一轨迹控制逻辑。

CPU 模拟先验证了协议和旧回执拒绝，证据在 `vr/fr1_001/checks/sync_mock_002/`。真实验证 `vr/fr1_sync_001` 进程退出 0，启动到完成 16.04 s，宿主加载高斯 3.94 s。实际完整 dry 有 2,408 条物理记录，轨迹 CSV、刚体 JSONL、接触 CSV 均与同模型、同路线的基线 SHA 一致，所有物理检查包括终点静止、净距和 guard 均维持 PASS。

| 物理 tick | 从请求到确认收图 | VR 取回 CPU RGB | PNG 生成与摘要 | 相机对离线最大误差 | 解码不同像素 |
|---|---:|---:|---:|---:|---:|
| 412，3.433 s | 324.18 ms | 231.88 ms | 87.28 ms | 0 | 0/307,200 |
| 440，3.667 s | 91.97 ms | 5.10 ms | 84.71 ms | 0 | 0/307,200 |

`sync_readback.json` 保存双方请求/回执和 PNG 摘要、全部等待阶段的单调时钟，以及三份物理文件的独立 SHA。两个 tick 都看到请求、GPU 渲染完成、确认收图、下一次物理步的严格先后关系。观察只有两个时刻，延迟仅供确认同步，不代表连续 30 Hz 实时运行。

## 复跑命令

在 Phase XIII 工程根执行，服务器已有依赖路径可以直接复用。若要从新目录编译，执行 CPU 准备命令。脚本只转存已有 VR-Robo checkout 的两组子模块文件。

```bash
vr_root=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/vr
vr_py=/home/dongxianghong/projects/s20_work/method_baselines/environments/pgsr_r0/bin/python
vr_cuda=/home/dongxianghong/projects/s20_work/method_baselines/environments/p1_3dgs
vr_src=/home/dongxianghong/projects/VR-Robo
taskset -c 24-27 bash scripts/phase13/vr/prepare.sh "$vr_root/build_repro_001" "$vr_src" "$vr_py" "$vr_cuda"
```

使用已验过的编译包复跑 L2。下面输出目录必须是新目录。GPU 门共用工程锁，要求开始时至少空闲 4,100 MiB。

```bash
vr_build="$vr_root/preflight_001"
vr_lock=/home/dongxianghong/projects/fly2twin_work/.phase12-gpu0.lock
vr_env="$vr_build/build-official-simple-knn/lib.linux-x86_64-cpython-311:$vr_build/site"
vr_repro="$vr_root/l2_repro_001"
mkdir "$vr_repro"
PYTHONDONTWRITEBYTECODE=1 "$vr_py" -m scripts.phase13.vr.demo fixture "$vr_repro/input"
PYTHONDONTWRITEBYTECODE=1 python3 -m scripts.phase13.vr.record "$vr_repro/render.json" -- \
  taskset -c 24-27 bash scripts/phase13/vr/gate_gpu.sh "$vr_lock" 4100 \
  env PYTHONPATH="$vr_env" PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$vr_build/app-cache" \
  "$vr_py" -m scripts.phase13.vr.demo render --vr-robo "$vr_src" \
  --rasterizer-root "$vr_build/build-official-rasterizer/lib.linux-x86_64-cpython-311" \
  --data "$vr_repro/input" --source-kind synthetic_four_clouds --output "$vr_repro/output"
```

自有模型与相机清单用同一个已编译环境。相机文件顶层为 `schema_version: 1`、`convention: opencv_c2w`、`frames`。帧记录要求 `id`、`c2w` 4×4、`K` 3×3、`width` 与 `height`。像素中心取整数，零 skew，位移用米。可加入 `tick`、`timestamp_s`。对于机载清单，增加 `--base-from-summary` 指向同目录 `summary.json`，适配器复核 `base_c2w @ base_from_camera`。

```bash
vr_run="$vr_root/own_scene_001"
mkdir "$vr_run"
PYTHONDONTWRITEBYTECODE=1 python3 -m scripts.phase13.vr.record "$vr_run/render.json" -- \
  taskset -c 24-27 bash scripts/phase13/vr/gate_gpu.sh "$vr_lock" 4100 \
  env PYTHONPATH="$vr_env" PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$vr_build/app-cache" \
  "$vr_py" -m scripts.phase13.vr.render --vr-robo "$vr_src" \
  --rasterizer-root "$vr_build/build-clipped-rasterizer/lib.linux-x86_64-cpython-311" \
  --ply "$vr_model_ply" --views "$vr_views_json" --output "$vr_run/rgb"
PYTHONDONTWRITEBYTECODE=1 "$vr_py" -m scripts.phase13.vr.verify render \
  "$vr_run/rgb" "$vr_views_json" "$vr_run/readback.json"
```

输出的 `render_manifest.json` 给出模型和清单摘要、实际 CUDA 扩展、每帧 `w2c`、转置世界到相机矩阵、投影矩阵以及可重开的 RGB SHA。支持冻结清单中失效帧原位报错，按有效帧计算成本。输出目录已存在时应以新运行目录重试并保留旧回执。

### 两次同步 dry 复跑

该命令从 `fr1/run_002` 读取冻结场景、位姿和新训练 PLY，输出新的探针目录。使用服务器已有的锁和编译包。

```bash
vr_real2sim=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
vr_env_dir="$vr_real2sim/vr/preflight_001"
vr_fr1="$vr_real2sim/fr1/run_002"
vr_sync="$vr_real2sim/vr/fr1_sync_repro_001"
bash scripts/phase13/vr/sync_run.sh "$vr_sync" "$vr_fr1" "$vr_env_dir" \
  "$vr_src" "$vr_py" "$vr_lock"
PYTHONDONTWRITEBYTECODE=1 "$vr_py" -m scripts.phase13.vr.sync_verify \
  --run "$vr_sync" --baseline "$vr_fr1/dry" --offline "$vr_real2sim/vr/fr1_001/c_views" \
  --report "$vr_sync/sync_readback.json"
```
