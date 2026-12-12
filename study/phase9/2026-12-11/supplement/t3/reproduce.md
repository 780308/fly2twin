# T3 复现和重开

从 Fly2Twin 仓库根运行。实验依赖同级 `fly2twin_work` 中的 Freiburg1 Room 原始数据、Phase VIII 米制 survey、Phase IX T2 导出、T3 冻结相机表及原生训练检查点。渲染阶段用 PyTorch 2.7.0+cu128、gsplat 1.5.3，CPU 阶段用 PGSR 环境中的 Open3D 0.19、TorchMetrics 1.7.4 和已缓存的 AlexNet。通过本地环境脚本加载同一套 Python、Node、FFmpeg 和权重位置。

```bash
source scripts/truck/env.sh
python -m unittest discover -s recon_core/tests -v

# 选择还未使用的运行编号。GPU 两臂串行。
bash scripts/phase9/t3/reproduce.sh render-cpu t3_recheck_001
bash scripts/phase9/t3/reproduce.sh render-gpu t3_recheck_001
bash scripts/phase9/t3/reproduce.sh score t3_recheck_001
bash scripts/phase9/t3/reproduce.sh publish t3_recheck_001
```

本次编号为 `t3_eval_001`。T0 使用 601,282 个三角面的冻结 TSDF；T2、T3 从完整导出 PLY 重开。新增 91 帧全部重渲染。旧 91 帧的 T3 重渲染，T0/T2 复用已归档的正式渲染并一起评分。运行入口核对两份冻结清单哈希、两路时间戳插值、相机外参、PLY SHA 和分辨率。新渲染为 `t3_eval_001_t{0,2,3}`，逐帧评分与全部 728 张对照页为 `t3_eval_001_score`，本地入口为 `t3_eval_001_viewer`，精选机位离线包为 `t3_eval_001_portable`，均位于 `../fly2twin_work/phase9_completion_20261211/`。

若需从初始化重训，可在显存空闲至少 3,300 MiB 时另外运行训练。续做使用已归档、身份可核验的 `t3_fit_001`，复测通过重开原导出完成。传入第三个参数可让渲染和打包使用新训练模型。CUDA 的拓扑变更和更新可能存在非逐位确定性。

```bash
bash scripts/phase9/t3/reproduce.sh train t3_fit_recheck_001
bash scripts/phase9/t3/reproduce.sh render-cpu t3_refit_recheck_001
bash scripts/phase9/t3/reproduce.sh render-gpu t3_refit_recheck_001 t3_fit_recheck_001
bash scripts/phase9/t3/reproduce.sh score t3_refit_recheck_001
bash scripts/phase9/t3/reproduce.sh publish t3_refit_recheck_001 t3_fit_recheck_001
```

## 浏览器和完整模型

直接打开 [仓库离线页](gallery/index.html) 即可看精选机位与视频。要查看全部 182 个固定相机和三维场景，从仓库启动本地服务器。

```bash
python3 -m viewer.tools.serve ../fly2twin_work/phase9_completion_20261211/t3_eval_001_viewer --port 8117
```

浏览器打开 `http://127.0.0.1:8117/`，可以选择新增或旧留出、机位和 RGB／中心放大／光轴深度／共同像素误差。页面的两个三维入口分别用原 `scene.json` 与渲染深度点云清单。按 W 移动，按 V 切换点云。跨设备查看时转发同一端口。完整 Gaussian PLY 约 225 MB（T2）和 242 MB（T3），用米制坐标和未量化 SH3 系数。

运行中的服务器用于自动读回。Node 来自 Native 环境，系统 `/usr/bin/node` 无法载入 `node:assert/strict`。浏览器功能检查使用软件 WebGL2。

```bash
source scripts/truck/env.sh
t3_work=../fly2twin_work/phase9_completion_20261211
node scripts/phase9/t3/check_browser.cjs \
  "$t3_work/t3_eval_001_viewer" "$t3_work/t3_eval_001_portable" http://127.0.0.1:8117 \
  "$t3_work/t3_eval_browser_recheck_001" ../fly2twin_work/progress/.browser
```

运行回执中的源码提交、运行时脚本哈希、环境及输入文件供复核。续做渲染的 `HEAD` 为 `465a4c96`，评分和打包为 `e54cec67`，命令分别登记执行时尚未提交的 T3 脚本内容和 SHA。渲染前空闲 4,455 MiB，分开的 GPU 进程峰值 Torch reserved 为 T3 532 MiB、T2 498 MiB，GPU 两臂命令共 5.15 秒。评分耗时约 63 秒，新增评测及展示约 0.6 GiB。核心数值测试 20/20 通过。 [运行回执](receipts/) · [评分与展示](results.md)

完整服务器资产从同级工作目录校验。新增和旧留出原始像素清单中的 364 个条目应在 Freiburg1 Room 数据根核验。

```bash
t3_receipts=$PWD/study/phase9/2026-12-11/supplement/t3/receipts
(cd ../fly2twin_work && sha256sum -c "$t3_receipts/server_artifacts.sha256")
(cd ../fly2twin_work/phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room && \
  sha256sum -c "$t3_receipts/evaluated_raw_inputs.sha256")
```
