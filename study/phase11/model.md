# Phase XI 完整高斯质量

本轮保留 **H2 seed 42、50k、完整 SH3、classic gsplat**。M1 完成 182 个开发机位的同权重抗锯齿对照。整图 LPIPS 在 180 个机位变差，8 个固定 ROI 的平均 LPIPS 增幅超过冻结门槛。M2 的原配方和定向采样延训至 52k，两臂均未达到模型门槛。模型提升状态为 **PARTIAL**。

## M1 同一 H2 权重双模式

| 指标 | Classic | Antialiased | 变化 |
| --- | ---: | ---: | ---: |
| 整图 PSNR，dB | 22.0311 | 21.9903 | −0.0408 |
| 整图 SSIM | 0.751674 | 0.751726 | +0.000052 |
| 整图 LPIPS-Alex | 0.237915 | 0.248002 | +4.240% |
| 中心框 LPIPS-Alex | 0.201799 | 0.212724 | +5.414% |
| 8 个固定 ROI 平均 LPIPS-Alex | 0.227356 | 0.232170 | +2.118% |
| 38 个固定尾部机位平均 LPIPS-Alex | 0.305594 | 0.315776 | +3.332% |
| 共同深度绝对误差 P50，mm | 20.566 | 20.047 | −2.525% |
| 共同深度绝对误差 P90，mm | 95.256 | 93.503 | −1.841% |
| 各臂深度覆盖率 | 99.3568% | 99.3321% | −0.0248 个百分点 |

每帧整图评分使用未掩膜的 640×480 RGB 共 307,200 像素。legacy 和 extra 各 91 帧，两组等权。配准深度共同域使用传感器有效、两臂光轴深度为正且 alpha ≥0.6 的交集，分别为 legacy 20,966,337／21,106,990 像素和 extra 20,905,253／21,046,156 像素。P50、P90 按组池化像素后等权。每组冻结的 19 个 H2 尾部机位用于两臂。LPIPS 整图在 legacy 和 extra 分别增加 3.981% 和 4.515%。暖气片的浅色纵纹 ROI 056 单独改善 5.93%，同帧斜边 ROI 却恶化 13.42%。图像对照反映了两种模式在细节和边界上的差别，模型门按全部固定机位和 ROI 判定。

- [联合评分与冻结门结果](evidence/model/summary.json) · [逐臂逐机位](evidence/model/per_frame.csv) · [逐机位配对差](evidence/model/paired.csv) · [固定 ROI](evidence/model/roi.csv)
- [开发集配对散点图](evidence/model/m1_paired.png) · [6 个直接渲染机位](evidence/model/direct_six_views.jpg) · [固定 ROI 029／056](evidence/model/m1_roi_1.jpg) · [固定 ROI 070／078](evidence/model/m1_roi_2.jpg)

gsplat 1.5.3 两臂使用相同的黑背景、完整 SH3、原光学相机、半像素主点偏移、`eps2d=0.3` 和 `RGB+ED`。antialiased 额外应用视角相关的投影协方差不透明度补偿。结果对应 classic 训练所得权重切换光栅模式的效果。通过同一模式重开完整 PLY，6 个诊断机位中，最差逐帧 RGB 平均绝对差 classic 为 8.51×10⁻⁸，antialiased 为 1.06×10⁻⁷。最大单像素光轴深度差分别为 1.660 mm 和 4.569 mm。纹理烘焙沿用通过选择的 H2 classic。[gsplat 1.5.3 光栅 API](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html) · [Classic 重开](evidence/model/reopen_classic.json) · [Antialiased 重开](evidence/model/reopen_antialiased.json)

## D1 与 C-res 的模型侧输入

D1 中的 TUM 照片、R0 classic、H2 classic 和 H2 antialiased 都采用冻结的 6 个光学机位。R0 的完整 SH3 直接渲染来自 Phase X，H2 在本轮由完整 PLY 读回。回执记录每图的光学相机矩阵，以及原始 PNG、渲染 NPZ 和可查看 PNG 的 SHA-256。D1 交给表面模块，用其固定 UV 表面采样和原生读回完成后续诊断。[D1 渲染身份](evidence/model/d1_receipt.json)

对 C-res，分别从 H2 和 R0 的完整 PLY 以 classic 光栅化同一顺序的 102 个训练源机位。每组保存 102 张真 640×480 PNG。用历史 30 个全尺寸与 72 个半尺寸槽位的规则重采样后，两组分别与各自 Phase X C0 图集内部的 **14,745,600 像素逐位一致**。这验证了送入 C-res 的源渲染与历史 C0 的颜色基线，表面采样与 Isaac 比较由下游完成。[源图读回](evidence/model/train_diagnostic.json)

## M2 训练侧诊断

在 150 万高斯上限下，历史增密 144 次事件中 110 次因容量跳过部分候选，第一次是第 2,901 步，最后一次实际增密事件是第 14,901 步。第 14k 步检查点中，1,402,223 个高斯有投影计数，其中 80,264 个平均投影梯度超过原配方的 0.0002。50k 时，模型最大尺度轴的中位数为 9.96 mm、P95 为 46.87 mm，透明度中位数为 0.0385。50k 检查点保留停止增密前的梯度累计状态。投影计数在遮挡判断之前计算。单个大尺度或低透明度粒子的责任需要逐像素贡献或受控消融确认。

复算 102 个训练源机位，低 alpha 像素率的中位数为 0.527%，RGB MAE 的逐机位中位数为 0.0360，高梯度像素 MAE 的逐机位中位数为 0.0945。后者与投影粒子数和低 alpha 像素率的 Spearman 相关分别为 0.160 和 0.276。113、393 帧的高梯度误差最大，低 alpha 像素占比为 2.02% 和 1.33%。321 帧的低 alpha 比例最高，为 4.68%，其高梯度误差低于前两帧。50k 时训练图访问次数为每帧 138–139。M2 用受控训练验证多采样高残差机位能否改善外观。[训练诊断](evidence/model/train_diagnostic.json) · [102 机位数据](evidence/model/train_sources.csv) · [训练图残差](evidence/model/m2_training_witnesses.jpg)

M2 固定 seed 42、H2 50k 起点及优化器、随机状态、光学相机、SH3 classic、150 万容量与 0.2 米制深度损失权重。原配方延训和候选各 2,000 步。候选只对 102 个训练源机位中的高、低梯度残差尾部各取 25 个，沿同一原始随机排列，在训练起点的未完成 epoch 之后每个 epoch 最多替换 8 次低尾访问为高尾访问。冻结记录包含 40 次替换、2,000 步顺序和全部来源，两臂均访问全部 362 个训练机位。历史 H2 全模型训练的 Torch 保留峰值为 2,830 MiB。延训使用 Phase X 既有的 4,100 MiB GPU 启动门。[冻结采样计划](evidence/model/m2_sampling_plan.json)

重开两条 52k 检查点，逐步核对历史 50k 样本顺序及本轮各自 2,000 次访问。两臂保持 1,497,688 个高斯、冻结拓扑和终值坐标学习率 2.36×10⁻⁶。最终采样器与 Torch RNG 状态相同。第一次替换发生在第 50,323 步，前 300 步的每百步损失均值最大浮点差为 9.69×10⁻⁸。两臂活跃训练耗时 21.71 和 21.62 秒，Torch 保留峰值各 1,870 MiB。[训练检查点重开](evidence/model/m2_training_readback.json)

| 182 个开发机位 | PSNR 变化 | SSIM 变化 | 整图 LPIPS 变化 | 8 个固定 ROI LPIPS 变化 |
| --- | ---: | ---: | ---: | ---: |
| 原配方 52k 对 H2 50k | −0.0582 dB | −0.001339 | +0.5533% | +2.7939% |
| 定向采样 52k 对 H2 50k | −0.0654 dB | −0.001610 | +0.6145% | +3.0797% |
| 定向采样 52k 对原配方 52k | −0.0072 dB | −0.000271 | +0.0608% | +0.2780% |

两条延训臂均通过相对 50k 的共同域 P50/P90 与覆盖率门。定向采样相对 50k 的深度 P50/P90 分别增加 0.310% 和 0.207%，覆盖率增加 0.0118 个百分点。与等步原配方配对时，legacy、extra 共同深度域分别含 20,972,545 和 20,911,137 像素，P50 增加 0.0249%，P90 下降 0.0163%，覆盖率减少 0.0060 个百分点。定向采样相对 50k 在 38 个固定尾部机位的 LPIPS 下降 0.644%，相对等步原配方下降 0.218%。全量整图 LPIPS 相对等步原配方有 111／182 个机位变差。当前证据覆盖 2,000 步和 2% 访问替换的这组配置，M2 在筛选完成后停止，未启动第二种子或候选纹理转换。

- [原配方对 50k](evidence/model/m2_control_vs_50k/summary.json) · [定向采样对 50k](evidence/model/m2_candidate_vs_50k/summary.json) · [等步对照与门槛](evidence/model/m2_candidate_vs_control/summary.json) · [逐机位等步差值](evidence/model/m2_candidate_vs_control/paired.csv)
- [等步配对散点图](evidence/model/m2_paired.png) · [固定 ROI 对照](evidence/model/m2_fixed_rois.jpg)

两条 52k 延训臂均导出完整 SH3 PLY，每份 371,428,156 字节。用 classic 对同一组 6 个见证机位重新光栅化，与相应检查点的输出比较。原配方和定向采样的最差逐帧 RGB MAE 分别为 8.64×10⁻⁸ 和 8.94×10⁻⁸，最大单像素米制深度差分别为 8.341 mm 和 4.830 mm，最大单像素 alpha 差分别为 0.000746 和 0.000785。[原配方 PLY 身份](evidence/model/m2_export_control.json) · [定向采样 PLY 身份](evidence/model/m2_export_candidate.json) · [原配方重开](evidence/model/m2_reopen_control.json) · [定向采样重开](evidence/model/m2_reopen_candidate.json)

## 运行和复算

4,455 MiB GPU 空闲时运行栅格化。M1 检查点双模式 364 帧在同一进程完成，Torch 保留峰值为 622 MiB，进程内计时 7.59 秒。H2 和 R0 训练源图各 102 帧，分别在进程内计时 4.04 和 3.83 秒。PLY 复开两模式共 12 帧，进程内计时 46.68 秒，含输入哈希和环境初始化。CPU 全量评分为 102.38 秒。首次直接调用 Python 时，gsplat 缺少已安装 CUDA 工具链的环境变量，运行在首帧失败。启用项目环境后复跑成功。原始日志与完整逐图回执在本轮工作目录 `model/`。[运行摘要](evidence/model/run_manifest.json)

在 Phase XI 工作树中运行以下命令。复算时将 `model_run` 改为 `model/` 内的新子目录。

```bash
source scripts/truck/env.sh
model_run="$FLY2TWIN_WORK/phase11_tum_pipeline_quality_20261212/run_001/model"
model_py="$FLY2TWIN_WORK/environment/native/bin/python"

taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.render \
  --work "$FLY2TWIN_WORK" --model H2-50k --representation ply \
  --scope sources --mode classic --output "$model_run/C-res_H2_classic"
taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.render \
  --work "$FLY2TWIN_WORK" --model H2-50k --representation checkpoint \
  --scope dev --mode classic antialiased --output "$model_run/M1_checkpoint"
taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.render \
  --work "$FLY2TWIN_WORK" --model H2-50k --representation ply \
  --scope d1 --mode classic antialiased --output "$model_run/M1_ply"
taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.render \
  --work "$FLY2TWIN_WORK" --model R0 --representation ply \
  --scope sources --mode classic --output "$model_run/C-res_R0_classic"
taskset -c 16-23 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase11.model.score \
  --work "$FLY2TWIN_WORK" --checkpoint "$model_run/M1_checkpoint" \
  --ply "$model_run/M1_ply" --output "$model_run/M1_score"
taskset -c 16-23 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase11.model.train_diagnostic \
  --work "$FLY2TWIN_WORK" --sources "$model_run/C-res_H2_classic" \
  --r0-sources "$model_run/C-res_R0_classic" --output "$model_run/M2_diagnostic"
taskset -c 16-23 env MPLCONFIGDIR="$model_run/mpl_cache" \
  ../s20_work/method_baselines/environments/pgsr_r0/bin/python -u -m scripts.phase11.model.figures \
  --work "$FLY2TWIN_WORK" --score "$model_run/M1_score" --ply "$model_run/M1_ply" \
  --output study/phase11/evidence/model --d1 "$model_run/D1"
```

M2 先锁定采样表，再串行占用 GPU。以下是本次实际命令的参数。

```bash
m2_pair="$model_run/M2_pair"
m2_base="$model_run/M1_checkpoint/classic"
taskset -c 16-23 env CUDA_VISIBLE_DEVICES="" MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.continue_h2 \
  --work "$FLY2TWIN_WORK" --plan "$m2_pair/plan.json" --freeze-from "$model_run/M2_diagnostic/train_sources.csv"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m2_arm in control candidate; do
    taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.continue_h2 \
      --work "$FLY2TWIN_WORK" --plan "$m2_pair/plan.json" --arm "$m2_arm" --output "$m2_pair/$m2_arm"
done
for m2_arm in control candidate; do
    taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.render \
      --work "$FLY2TWIN_WORK" --model H2-50k --representation checkpoint --scope dev --mode classic \
      --continuation "$m2_pair/$m2_arm/receipt.json" --output "$m2_pair/render_$m2_arm"
done

taskset -c 16-23 env CUDA_VISIBLE_DEVICES="" MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.continue_h2 \
  --work "$FLY2TWIN_WORK" --audit-pair "$m2_pair" --plan "$m2_pair/plan.json" \
  --output study/phase11/evidence/model/m2_training_readback.json
taskset -c 16-19 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase11.model.score \
  --work "$FLY2TWIN_WORK" --classic-pair "$m2_base" "$m2_pair/render_control" --output "$m2_pair/score_control_vs_50k"
taskset -c 20-23 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase11.model.score \
  --work "$FLY2TWIN_WORK" --classic-pair "$m2_base" "$m2_pair/render_candidate" --output "$m2_pair/score_candidate_vs_50k"
taskset -c 16-23 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase11.model.score \
  --work "$FLY2TWIN_WORK" --classic-pair "$m2_pair/render_control" "$m2_pair/render_candidate" \
  --output "$m2_pair/score_candidate_vs_control"
taskset -c 16-23 env MPLCONFIGDIR="$model_run/mpl_cache" \
  ../s20_work/method_baselines/environments/pgsr_r0/bin/python -u -m scripts.phase11.model.figures \
  --work "$FLY2TWIN_WORK" --score "$m2_pair/score_candidate_vs_control" --m2 "$m2_pair" \
  --output study/phase11/evidence/model
```

52k 完整 PLY 的导出、同机位光栅化和像素复核命令如下。

```bash
for m2_arm in control candidate; do
    taskset -c 16-23 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase10.training.fit export \
      "$m2_pair/$m2_arm/restart.pt" "$m2_pair/${m2_arm}_export"
done
for m2_arm in control candidate; do
    taskset -c 16-23 env MKL_NUM_THREADS=2 "$model_py" -u -m scripts.phase11.model.render \
      --work "$FLY2TWIN_WORK" --model H2-50k --representation ply --scope d1 --mode classic \
      --continuation "$m2_pair/$m2_arm/receipt.json" --continuation-export "$m2_pair/${m2_arm}_export" \
      --output "$m2_pair/ply_$m2_arm"
    taskset -c 16-23 env MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$model_py" -u -m scripts.phase10.training.verify_export \
      "$m2_pair/render_$m2_arm" "$m2_pair/ply_$m2_arm" "study/phase11/evidence/model/m2_reopen_$m2_arm.json"
done
```
