# Truck 运行环境与接口验证

本轮从提交 `33ca592` 建立独立工作树 `fly2twin_truck`，分支为 `repro/truck-refined`。模型、输入和实验记录都在同级 `fly2twin_work`。以下命令从服务器登录目录执行。

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
python -m recon.cli run --help
python -m unittest discover -s recon_core/tests -v
python -m pytest -q tests -rs
```

| 项目 | 实测 |
|---|---|
| GPU | RTX PRO 6000 Blackwell，驱动 580.142，计算能力 12.0。初次盘点 97,887 MiB 中有 6,524 MiB 空闲。 |
| 构建和执行 | Python 3.11.16，PyTorch 2.7.0+cu128，CUDA 编译器 12.9，沿用 gsplat 和 fused-ssim 原生扩展。训练和深度任务共用文件锁。 |
| 相机工具 | pycolmap 4.2.0 可调用 global_mapping 和 bundle_adjustment。B 的相机初始化、匹配和 BA 使用 CPU。 |
| 几何评价 | 专用 pgsr_r0 解释器实际导入 Open3D 0.19.0。上游 Tanks and Temples 工具提交 2a0d1b25。本轮将配准与双向最近邻计算移植到该版本。 |
| 影像与展示 | OpenCV 4.11、Pillow 11.2、FFmpeg 9.0.1。查看器的 three.js 构建文件从同主机同版本工作树补齐。 |
| 环境修复 | TorchMetrics 1.7.4、Lightning Utilities 0.14.3、safetensors 0.5.3 和缺少的 markdown-it-py、mdurl、wadler-lindig 安装到任务环境。加载该目录后 pip check 通过。 |
| 源码检查 | 核心 17 项通过。仓库测试 131 项通过，1 项因缺 office_gs_02 的本地参考窗跳过。 |

**实际 CUDA 检查。** 在 B 的 18 图先导模型中取第一张训练照片，将 2,809 个有颜色的稀疏点渲染到 320×178。RGB 平均绝对误差为 0.21759，反传得到位置梯度范数 0.03285。另用历史 Counter 的完整 SH3 PLY 生成并解码 12 帧 H.264，核对漫游脚本与 FFmpeg。Truck 的正式影片和评价另见总入口。

```bash
flock "$FLY2TWIN_WORK/environment/continuation/gpu.lock" python -m scripts.truck.gpu_probe \
  "$FLY2TWIN_WORK/data/prepared/B-pilot" "$FLY2TWIN_WORK/environment/truck/real-sparse-gsplat.json"
python -m recon.cli run --config configs/truck/A-intake.yaml --through pose
python -m recon.cli run --config configs/truck/B-intake.yaml --through pose
```

A、B 的 CLI 都实际执行了 prepare、pose。各自的 `intake/latest.json` 保存内容指纹和目录。深度适配脚本使用自己的模型网格、光轴深度和真实相邻训练图；训练入口接入同一仓库的 gsplat 训练器。运行时的模型、先验、相机、随机种子和 schedule 记录在每个正式目录的 `train/identity.json`。

**Omega 权重。** 本机对官方 512 checkpoint 指定修订的请求返回 HTTP 401，服务标记为 GatedRepo。当前环境无该权重缓存和已授权凭证。恢复时需由有资格的账户按官方流程取得模型访问权，在服务器已有 Hugging Face 认证机制中配置后重新验证 SHA-256，再从四张真实训练图开始。明文凭证无需进入本仓库。[官方模型](https://huggingface.co/facebook/VGGT-Omega)

[硬件、解释器与模块位置](../../../fly2twin_work/environment/truck/inventory.txt) · [修复后的依赖检查](../../../fly2twin_work/environment/truck/secondaries.log) · [GPU 探针结果](../../../fly2twin_work/environment/truck/real-sparse-gsplat.json) · [Omega 访问记录](../../../fly2twin_work/environment/truck/depth/omega-access.json) · [单元测试输出](../../../fly2twin_work/environment/truck/pytest.log)

AlexNet 感知评价主干已从 PyTorch 官方分发文件下载，SHA-256 为 `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`。本机 LPIPS 对同图为 0，对局部测试块变化为 0.61696。正式评价输入为各固定机位保存的 8 位 RGB 渲染。为支持新检出目录直接起站，当前分支附有查看器所需的 three.js 0.180.0 两个发行模块和已有许可证。[主干与实测](../../../fly2twin_work/environment/truck/alex-ranges.log) · [逐图评价实现](../../scripts/truck/saved_lpips.py)
