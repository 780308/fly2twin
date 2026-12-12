# Phase X Freiburg1 Room training

在 Fly2Twin 仓库根执行。运行目录为同级
`fly2twin_work/phase10_tum_quality_20261212/run_001/training`。冻结的 362 张训练帧来自
Phase VIII 米制 survey。两个先前已查看的 91 帧开发集来自同一 survey 和 Phase IX
`t3_holdout_001`。用原始 640×480 Kinect 光学相机，预测光轴深度单位为米。训练缓存只含训练图。
原始深度除以 5,000，再用独立深度和 RGB 时间戳的 mocap 位姿投影到 RGB 图并做 z-buffer。
gsplat 在主点加入 0.5 像素以匹配其采样中心。所有相机内参、外参和曝光在拟合与评测中锁定。

```bash
source scripts/truck/env.sh
phase10_train="$FLY2TWIN_WORK/phase10_tum_quality_20261212/run_001/training"
phase10_python="$FLY2TWIN_WORK/environment/native/bin/python"
"$phase10_python" -m scripts.phase10.training.cache_train "$phase10_train/input_cache"
"$phase10_python" -m scripts.phase10.training.uniform_seed "$phase10_train/independent_init/H2.npz"
"$phase10_python" -m scripts.phase10.training.profile 1500000 "$phase10_train/profile_1500000.json"
"$phase10_python" -m scripts.phase10.training.render_dev R0 "$phase10_train/references/R0"
../s20_work/method_baselines/environments/pgsr_r0/bin/python \
  -m scripts.phase10.training.render_dev T0 "$phase10_train/references/T0"
"$phase10_python" -m scripts.phase10.training.score_dev T0 "$phase10_train/references/T0" \
    "$phase10_train/references/score_T0_vs_R0"

bash scripts/phase10/training/run_segment.sh R1 42 2000
bash scripts/phase10/training/run_segment.sh H1 42 5000 2000 4000
bash scripts/phase10/training/run_segment.sh H1 42 10000 6000 8000
bash scripts/phase10/training/run_segment.sh H2 42 10000 2000 4000 5000 6000 8000
bash scripts/phase10/training/run_formal.sh
```

各阶段 GPU 串行。正式调度在 500 以后每 100 次更新尝试致密化，在第 15,000
次更新前停止拓扑变更。每 3,000 次更新重置透明度，最高 SH 阶在 1,000 次间隔逐阶启用。
坐标学习率在 30,000 步降到初值的 1%。按实测显存将在线高斯数限制在 1,500,000。
准备超过上限时，以既有 densification 梯度对候选稳定排序，再按剩余容量挑选。
R1 保留旧 2,000 步学习率衰减和 500 步 SH 间隔。H1 用历史 18,768 点，H2 从此次训练原始深度登记的
2 cm 占据体素中独立、均匀地抽 60,000 点。D1 保留 Pearson 深度，只去掉米制 Smooth L1 的权重。
训练使用单张原始分辨率图，固定黑背景，RGB 损失为 0.8 L1 + 0.2 DSSIM。重启文件包含高斯、
各参数 Adam 状态、学习率调度、densification 数组、全部随机状态和当前 epoch 的排序及访问记录。
强制停止后使用新的空闲显存检查，再从最后完成的原子写入文件继续。

`render_dev` 从完整 PLY 或训练检查点直接在固定相机渲染。使用 `--train-ids 94 95 275`
可导出着色用训练机位的 RGB、光轴深度与透明度。`score_dev` 在这两套已冻结的开发图中计算每帧 RGB、
像素池化共同深度误差、独立覆盖率和固定 ROI；`evaluation.json` 中的主门按两组开发集的成对指标等权汇总，
尾部使用各组参考 R0 的最差五分之一机位。全量指标均使用直接渲染的 640×480 像素，无额外相机、
图像对齐或色彩调整。PNG/PLY/NPZ 的原始源和哈希由回执登记。`fit export` 产出完整 SH3 PLY、
初始化点云、相机表与 scene.json，`verify_export` 可对照同机位的原检查点渲染。

## 延训与完整模型复核

在工作树根执行以下命令，`final_step` 取交付配置中的选模步数。用 `systemd-run --user`
启动耗时工作可将进程保存在独立用户服务中。从失败任务的日志和最后原子写入的 `restart.pt`
继续。GPU 调用串行，训练预检要求 `nvidia-smi` 至少有 4,100 MiB 空闲。

```bash
final_step=50000
bash scripts/phase10/training/run_segment.sh H2 42 40000 32000 34000 35000 36000 38000
bash scripts/phase10/training/finish_gpu.sh extend 45000
bash scripts/phase10/training/finish_gpu.sh extend 50000
bash scripts/phase10/training/finish_gpu.sh verify "$final_step"
bash scripts/phase10/training/verify_selected.sh "$final_step"
bash scripts/phase10/training/finish_gpu.sh seed43 "$final_step"
```

第二随机种子的 50k 结果分别与 R0 和 seed42 在同一冻结开发集上比较。训练入口
自动生成对 R0 的评分，以下 CPU 命令复算同一对种子的深度共同域和固定难例，
并更新汇总。

```bash
repeat_pair="$phase10_train/paired/H2-seed43-vs-seed42-050000"
"$phase10_python" -m scripts.phase10.training.score_dev H2-seed43 \
    "$phase10_train/H2-seed43/dev_050000" "$repeat_pair" \
    --baseline "$phase10_train/H2-seed42/dev_050000" --base-label H2-seed42
../s20_work/method_baselines/environments/pgsr_r0/bin/python \
    -m scripts.phase10.training.collect "$phase10_train/summary"
"$phase10_python" -m scripts.phase10.training.cost "$phase10_train/summary"
```

`cost.json` 的正式累计优化时间按每条训练臂的最终成功端点汇总，包含由原子检查点
保留的较早进程工作。GPU 进程时间另按成功分段、已记录的中断期下界、显存测量
和渲染评分回执记账，每个进程的时间只进入一次。

配方以训练原始 362 帧为输入。固定相机、曝光、坐标学习率终值 `2.36e-6` 与 30k
模型的增密停止设置在延长段中保持。R1/H1/H2/D1 的对照数据、各次优化更新访问统计、耗时、
显存和高斯尺度由运行目录中的 `summary` 和配置回执提供。小块开发图的原像素缓存可释放，
逐帧评分与渲染回执继续随结果保存。

`verify` 在独立进程从完整 PLY 渲染全部 182 张开发图和 9 张固定训练诊断图。
`verify_selected.sh` 复算画质、比较 PLY 与原检查点的 RGB、透明度及米制光轴深度渲染，
并保存原图、旧 T3 与新模型的固定区域截图。
