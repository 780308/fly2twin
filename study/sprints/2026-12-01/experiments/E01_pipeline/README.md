# E01 单窗口微型重建运行登记

成功运行目录为 `fly2twin_work/sprint_20261201/E01_truck_D_micro_r2`，源码基线为 `69a38c381083ea61867e6cf852be31ff2521485a`。输入划分与相机来自 `fly2twin_work/data/prepared/D`；`identity.json` 记录原始与本轮清单、相机和所有选中 JPG 的 SHA-256，选中训练图在 `depth/windows.json` 另列。使用 D 的相机而在本轮重新运行了深度、融合、外观、评价和导出。历史 D 的只读重开另外写在 `historical-D/`。[逐阶段教程](../../pipeline_walkthrough.md) · [运行身份](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/identity.json) · [历史输入文件指纹](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/historical-D/inputs.json)

## 重跑命令

从 `fly2twin_sprint_20261201` 工作树根启动，使用新的运行名。原版 VGGT 深度子进程自动加入现有的 `environment/truck/depth/python` 依赖层。其余阶段沿用 `scripts/truck/env.sh` 的本地解释器和依赖。历史重开命令单独提交，和训练任务共享同一 GPU 锁。

```bash
source scripts/truck/env.sh
e01_run="$(realpath -m ../fly2twin_work/sprint_20261201/E01_truck_D_micro_repeat)"
e01_script="$PWD/study/sprints/2026-12-01/experiments/E01_pipeline/run.py"
python -u "$e01_script" "$e01_run" intake
setsid -f bash -c 'exec "$1" -u "$2" "$3" run >> "$3/runner.log" 2>&1' \
  _ "$(command -v python)" "$e01_script" "$e01_run" </dev/null >/dev/null 2>&1

# 主链完成后，重开历史 D 的冻结开发视角。
setsid -f bash -c 'exec "$1" -u "$2" "$3" historical >> "$3/historical.log" 2>&1' \
  _ "$(command -v python)" "$e01_script" "$e01_run" </dev/null >/dev/null 2>&1
```

每阶段命令、输出标记、退出码写入 `evidence/`。已记录成功的阶段可用同一个命令恢复，只有明确失败或部分训练的 run 需要按日志原因换新运行名。每次 CUDA 命令独立获取实际项目锁并测显存；基线空闲 6,524 MiB，入场门槛 6,293 MiB，采样保留 1,305 MiB。设备数据为总卡剩余显存的采样差值，包含同卡其他进程的瞬时影响；原版 VGGT 和 gsplat 自报 allocator 峰值另有记录。[GPU 入场与阶段证据](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/evidence/)

## 资源和文件证据

| 阶段 | 墙钟秒 | 最大 RSS MiB | 设备增量峰值 MiB | 产物新增字节 |
| --- | ---: | ---: | ---: | ---: |
| 01 冻结和哈希 | 2.22 | 40.2 | — | 1,626,699 |
| 02 CLI intake / pose | 0.27 | 86.6 | — | 2,643,717 |
| 03 GPU 深度 | 9.82 | 7,007.4 | 4,810 | 15,336,305 |
| 04 窗口尺度 / 融合 | 0.87 | 213.3 | — | 20,812,639 |
| 05 GPU 训练 | 5.18 | 1,941.6 | 1,308 | 69,337,646 |
| 06 GPU checkpoint 导出和评价 | 1.59 | 1,067.2 | 910 | 82,375,794 |
| 07 GPU PLY 独立重开 | 1.59 | 1,038.9 | 930 | 1,222,345 |
| 08 GPU H.264 路径视频 | 2.22 | 1,131.4 | 932 | 958,098 |
| 09 教学图与逐步追踪 | 0.80 | 192.4 | — | 1,369,472 |
| 10 GPU 历史 D 31 视角重开 | 4.56 | 1,782.6 | 1,410 | 43,482,113 |
| 11 白名单展示包 | 0.07 | 35.3 | — | 13,218,644 |
| 12 浏览器功能和截图 | 33.49 | 93.6* | — | 1,478,577 |

*浏览器项为 GNU time 的单进程峰值统计，未对浏览器多进程 RSS 求和。全部阶段结束时 r2 记录 255,018,045 字节，含保留的 r2 重试日志和浏览器截图。

最大设备增量出现在深度阶段，采样最少空闲 1,714 MiB，PyTorch 最高 allocated/reserved 为 3,528/4,144 MiB。深度模型前向自身 0.496 秒，墙钟还包含加载、校验、序列化等。成功运行 GPU 阶段墙钟合计约 25 秒（含历史 D），各阶段数值在 30 GPU 分钟和 4 GiB 新产物预算内。关键输出的大小和 SHA-256 见 `teaching/checks.json`。VGGT-1B 源码固定于 `a288dd0f14786c93483e45524328726ab7b1b4ce`，权重 revision `860abec7937da0a4c03c41d3c269c366e82abdf9`，SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。[深度窗口报告](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/depth/K000/report.json) · [初始快照与模型指纹](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/teaching/checks.json)

首次尝试 `E01_truck_D_micro` 在模型加载前因 `huggingface_hub` 未出现在默认环境的模块搜索路径而退出（0.77 秒，GPU 设备使用增量为零）。以新目录重试时使用已有 VGGT 依赖层。r2 的首次教学命令早于教学脚本写入完成，退出码和 stderr 保留在 `evidence/retries/09-teaching.log`，成功恢复只重跑 CPU 教学环节。成功主链的八个阶段产物和历史 PLY 均未被重写。[第一次深度启动日志](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro/evidence/03-depth.log) · [教学重试原日志](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/evidence/retries/09-teaching.log)

## 本机展示

[E01 教学页](http://127.0.0.1:8771/) 由本机 8771 端口服务，启动 PID 为 1193594。托管根为运行目录的 `showcase/`，白名单包含教学图片、完整模型和点云、配套场景信息、固定开发视角对照和视频。探针核对首页 HTTP 200，模型与视频字节请求 HTTP 206，训练 checkpoint 路径 HTTP 404。[服务 PID 和完整重开命令](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/serve.json)

如进程退出，从工作树根用下面的命令重开。

```bash
e01_run="$(realpath ../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2)"
export PYTHONPATH="$PWD"
e01_server="$PWD/study/sprints/2026-12-01/experiments/E01_pipeline/serve.py"
setsid -f bash -c 'printf "%s\n" "$$" > "$1/serve.pid"; exec python3 -u "$2" "$1" --port 8771 >> "$1/serve.log" 2>&1' \
  _ "$e01_run" "$e01_server" </dev/null >/dev/null 2>&1
```

浏览器检查在 SwiftShader 上加载了完整 286,771 个 Gaussian，执行了 W 移动和 V 点云切换，从浏览器读取并跳播了 8 秒 MP4 的第 3 秒。首轮 HTTP 服务未实现 Range，浏览器反馈 seek 超时；改用项目已有 Range 处理后通过。检查保留通过报告和图，首轮失败另归档。[浏览器检查](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/browser/report.json) · [首轮浏览器失败日志](../../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/evidence/retries/11-browser.log)
