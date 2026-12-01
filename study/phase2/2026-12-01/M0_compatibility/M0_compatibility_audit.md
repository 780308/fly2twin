# M0 默认融合兼容性与 Truck D 数据身份审计

**实施、独立复核及决策签收通过。** [独立重算记录](../../../../../fly2twin_work/phase2_20261201/review_01/m0_independent.json)。 `P2-M0-D-default` 的本机运行 `m0_default_01` 于 2026-12-01 23:23:16–23:23:25（UTC+08）重放了 Truck D 220 张训练图的默认融合。新产物有 **225,802 点**，与生产结果及第一轮默认回放的 **9/10** 项文件 SHA-256 相同。第 10 项 `report.json` 的唯一差异是耗时。历史训练身份、全量 SH3 PLY 和 31 个固定开发视角的评价记录均已核对。 [三方 SHA 对照](fusion_sha256.csv) · [运行记录](../../../../../fly2twin_work/phase2_20261201/m0_default_01/)

## 源码和默认参数

基线 `69a38c381083ea61867e6cf852be31ff2521485a` 与执行提交 `5e15bd174be190fca433ca10e472faf314441cd3` 在生产路径有 6 个实现文件差异，另有 `recon_core/tests/test_fusion.py` 增加覆盖。运行中的 `recon` 从第二阶段工作树导入。历史训练身份记录的提交为 `287440d213c3bce71475c9072b80a697eb3e5f49`，该提交的训练器和外观适配器源码 SHA 都能由 Git 重算，和身份文件相符。 [原始源码 diff](../../../../../fly2twin_work/phase2_20261201/m0_default_01/source.diff) · [实施入口 SHA](../../../../../fly2twin_work/phase2_20261201/m0_default_01/implementation.sha256)

| 核对项 | 原有默认与当前执行路径 |
| --- | --- |
| 置信度、连续性 | `confidence_quantile=0.5` 直接调用原来的 `np.median`，保留严格大于中位数的正深度像素，局部 3×3 相对深度边缘阈值为 `0.03`。 |
| 多视图支持 | `min_support=2`、`support_log_ratio=0.03`。通过条件为 `support >= min(2, max(seen, 1))`，每个邻居要求绝对对数深度比严格小于 `0.03`。单向排名最多取 6 个，随后以并集对称化，D 实测每帧 6–16 个邻居，中位 7 个。 |
| 体素和截断 | 基础体素 `0.02` 工作单位，仍采用每体素均值、原来的自适应扩体素策略、`300000` 点上限、`0.3 < z < 4.0` 和步长 2。D 基础体素已低于点上限。 |
| 窗口尺度 | `scale-mode=shared` 保留轨迹锚点和相邻窗口共享深度边。轨迹跨度阈值 `0.3` 工作单位，共享帧数阈值 3。 |
| 回访和诊断 | 默认关闭回访和 `study-diagnostics`。显式启用回访时，核心仍求同一个截断更新量，附加诊断在请求后才记录同一组匹配的残差和帧间隔。原始 D 融合报告的 `revisit` 为 `null`。 |
| 拆分、复制、剪枝及透明度重置 | `densification_enabled=True` 保留梯度累积、增长和剪枝。D 计划的细化起止为 250/7,500，间隔 50，透明度每 1,500 步重置，`reset_at_zero=False`。显式关闭 densification 时仍保留该重置调度。 |
| 深度损失 | Truck 入口继续显式传入 `depth_lambda=0.1` 和 `aniso_lambda=0.1`。D 深度项仍对有效像素计算渲染与先验的逆光轴深度 Pearson 损失，加到`0.8 L1 + 0.2 (1-SSIM)`和各向异性损失上。 |
| 初始化及训练记录 | 默认从融合 `initial.npz` 读取，使用 `default_rng(42).choice(..., replace=False)` 选取 40,000 个种子。独立初始化路径、嵌套采样、起始回调和优化更新审计均由调用者显式传入。 |

有两处默认接口的增量字段。核心体素返回字典在原来的 `points_2cm` 之外增加了 `points_at_base_voxel`，Truck 继续在报告中使用 `points_at_base_voxel`，抽取 `points_2cm` 的通用调用者仍能读到原键。新训练的 `strategy` 配置序列化增加 `densification_enabled: true`。审计复算的策略在取出这个新字段后与历史 `config.json` 逐字段相等。 [默认运行配置](../../../../../fly2twin_work/phase2_20261201/m0_default_01/effective_fusion_config.json) · [历史配置与训练身份核对](../../../../../fly2twin_work/phase2_20261201/m0_default_01/d_identity_checks.json)

## 真实融合回放与测试

输入为历史 `data/prepared/D` 和 `truck/D/depth/vggt-1b` 的 18 个 16/12/4 窗口。251 张 979×546 RGB 和原顺序标识、冻结 220/31 划分、相机 `K`/`c2w` 与 RGB SHA 逐一核对。时间字段为静态图的排序占位。相机光轴向右、向下、向前，`c2w` 从相机映射到世界。VGGT-1B 权重文件和每窗预测分别匹配历史 SHA；VGGT 网格为 518×294，RGB 使用全帧 PIL bicubic 缩放。D 复用历史 A 的同图 VGGT 预测，窗口图像输入全部来自训练集。31 张开发图参与 SfM，评价为固定相机 RGB holdout。 [RGB 清单](../../../../../fly2twin_work/phase2_20261201/m0_default_01/rgb_sha256.csv) · [完整身份与 SHA](../../../../../fly2twin_work/phase2_20261201/m0_default_01/d_identity_checks.json)

深度缓存形状为 `(251,294,518)`，有效训练槽为 220，开发槽 31 个的深度全部为零且掩码为空。融合的训练有效像素为 **16,309,826**，多视角一致性保留 **4,003,102** 个步长 2 候选，体素聚合产出 **225,802** 个点。回放体素 PLY 的 SHA-256 为 `b6976e49f4127b2857db7bea079cc467a51879fe82650da0b4f9057b5ab5e245`。三份融合报告分别为生产 9.4815 秒、第一轮回放 9.3171 秒、本次 8.9361 秒，移除 `seconds` 后结构完全相等。CPU 外部墙钟耗时为 9.07 秒，峰值 RSS 为 1,475,092 KiB。 [逐项验证](../../../../../fly2twin_work/phase2_20261201/m0_default_01/replay_checks.json) · [回放标准输出](../../../../../fly2twin_work/phase2_20261201/m0_default_01/full_fusion.stdout) · [资源和退出码](../../../../../fly2twin_work/phase2_20261201/m0_default_01/full_fusion.time)

核心测试 **20/20** 通过。通用测试 **131 通过、1 跳过**，跳过项按仓库约定需要本地 `office_gs_02` 参考窗口。现有 Day 5 专项测试 **2/2** 通过。融合、三项测试和两项审计最终退出码均为 0。 [核心测试](../../../../../fly2twin_work/phase2_20261201/m0_default_01/core_tests.stderr) · [通用测试](../../../../../fly2twin_work/phase2_20261201/m0_default_01/general_tests.stdout) · [专项测试](../../../../../fly2twin_work/phase2_20261201/m0_default_01/study_controls.stderr)

## 训练接力、导出与历史评价

新回放 `initial.npz`、历史融合原件、历史训练目录保存的副本、训练身份记录的 SHA 均为 `57c018c10456435cc4a4fb370ef7f5e27b6bf79f70bc7e1453512db8f8b61641`。审计调度只把训练输入适配器最后的相机张量放到 CPU，逐元素复算并匹配了训练保存的 **40,000** 个种子索引。220/220 训练帧的先验掩码像素数匹配历史训练记录，完整访问账本共 **15,000** 步，每帧 68–69 次。当前和历史的归一化中心、半径和场景尺度匹配，归一化半径为 3.6476272168 SfM 工作单位。 [身份验证脚本](verify_d_identity.py) · [数据和训练账本校验](../../../../../fly2twin_work/phase2_20261201/m0_default_01/d_identity_checks.json)

历史导出 `cloud.ply` 的 **225,802** 行 XYZ 与回放 `fused.ply` 逐元素一致。导出云从 float32 初始化数据执行 RGB 整数量化，融合 PLY 从量化前的 float64 路径编码，导致 **9,267/677,406** 个半整数上的通道值相差 1 个 uint8 单位。导出云与重新从回放 `initial.npz` 量化的结果逐元素一致。历史 `gaussians.ply` 的 SHA-256 为 `f75343717fee18b4e5af5509b77d1faf9f846ea18c1c031d027d9eca5c10a422`，与历史重载记录一致；在 CPU 重新读取的 **1,117,101** 行均为有限值，保留了完整 SH3 的 3 个 DC 与 45 个高阶系数。历史 checkpoint 的配置也经 CPU 重读与保存配置核对。 [点云量化验证](../../../../../fly2twin_work/phase2_20261201/m0_default_01/replay_checks.json) · [模型和指标身份](../../../../../fly2twin_work/phase2_20261201/m0_default_01/d_identity_checks.json)

| 历史评价 | 固定开发视角 | PSNR (dB) | SSIM | LPIPS Alex |
| --- | ---: | ---: | ---: | ---: |
| checkpoint | 31 / 31 | 19.77353830 | 0.76041794 | 0.17992689 |
| 独立重开 PLY | 31 / 31 | 19.77353034 | 0.76041814 | 0.17992548 |

两个评价卷的均值均从历史逐帧 CSV 复算，每视角 640×357、228,480 个有效像素、218,610 个 SSIM 中心。历史重新渲染的 `views.csv` 与 `summary.json` 分别与 checkpoint 和 PLY 的原评估逐字节一致；LPIPS 来自保存图像的历史 AlexNet 评价。本轮新增计算为默认融合和 CPU 身份审计，表内训练和渲染均为历史证据。审计首次读取 checkpoint 时遇到保存的 `TorchVersion` 类型。复核脚本为该类型设置了局部白名单，继续以 `weights_only=True` 重读成功，首轮错误日志已保存。 [首轮读取日志](../../../../../fly2twin_work/phase2_20261201/m0_default_01/attempt1-identity.stderr) · [历史重新渲染](../../../../../fly2twin_work/sprint_20261201/E01_truck_D_micro_r2/historical-D/summary.json)

## 复跑命令

以下命令从第二阶段工作树根目录运行，回放使用新目录。

```bash
source scripts/truck/env.sh
export CUDA_VISIBLE_DEVICES=""
m0_repeat="$FLY2TWIN_WORK/phase2_20261201/m0_default_repeat_$(date +%Y%m%d_%H%M%S)"
mkdir "$m0_repeat"
git rev-parse HEAD > "$m0_repeat/source_commit.txt"
python scripts/truck/depth_fuse.py \
  --input "$FLY2TWIN_WORK/data/prepared/D" \
  --depth "$FLY2TWIN_WORK/truck/D/depth/vggt-1b" \
  --output "$m0_repeat/full_fusion" --cap 300000
python study/sprints/2026-12-01/experiments/E01_pipeline/verify_full_fusion.py \
  "$FLY2TWIN_WORK" "$m0_repeat" > "$m0_repeat/replay_checks.json"
python study/phase2/2026-12-01/M0_compatibility/verify_d_identity.py \
  "$FLY2TWIN_WORK" "$m0_repeat" > "$m0_repeat/d_identity_checks.json"
python -m unittest discover -s recon_core/tests -v
python -m pytest tests -q -rs -p no:cacheprovider
```
