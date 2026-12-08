# Windsor 完整展示资产与独立重开

512×288、15,000 步、种子 42 的资产包含 669,540 个 SH3 Gaussian，完整 PLY 大小为 166,047,451 字节。融合点云有 235,189 个点，碰撞 OBJ 含 62,852 个顶点、116,346 个三角面。RGB 优化只更新 Gaussian；相机、融合点和表面来自同一套冻结 M7 几何。光学相机右、下、前，位姿为 c2w，距离以 SfM 工作单位表示。浏览器显示的竖直方向由训练相机估计，未作重力或米制标定。[展示首页](http://127.0.0.1:8784/) · [服务器文件目录](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w3_final_512_42_01) · [完整资产指纹和相机读回](asset_readback.json)

- **看外观和点云。** 首页选择「打开交互模型」，W 键移动，V 键切换融合点云。独立 Chromium 下载的 high.spz 为 14,680,319 字节，SHA-256 与本地完整 SH3 网页表示逐字节相同。模型显示 669,540 个 Gaussian，已实际改变相机位置并切换点云。网页使用压缩 SPZ，独立数值评价使用原始 PLY。[实机截图](browser_evidence.jpg) · [网页下载、键盘与视频回执](browser_model.json)
- **看转弯与侧移。** 在播放器跳到 19.875 秒，采集段从此开始的一秒中光轴转了 42.44°。从 24 秒起，历史路线逐渐加入横向位移，最大为 0.15893 工作单位。最终视频为 H.264、640×360、24 fps、720 帧、30 秒；七项路线数组和元数据逐数组等于历史路线。浏览器实测视频寻址和 HTTP 206 范围读取。[完整视频](/home/dongxianghong/projects/fly2twin_work/phase4_20261208/w1_windsor_512_s42_r2/video/walkthrough.mp4) · [同路线三模型对照](../figures/w3-route-comparison.jpg)
- **查表面。** 打开「查询碰撞网格」，拖动旋转，单击三角面获取坐标或切换线框。浏览器实际命中 (0.9874, 0.2701, 1.0999)。CPU 从 OBJ 重建射线场景，在 22 个开发相机、原生网格每隔 8 像素采样，204,160 / 303,952 条射线命中。用这个数衡量被重建的可见面；导航仍需单独验证。[查询页面](http://127.0.0.1:8784/surface.html?run=windsor) · [交互回执](browser_interaction.json)
- **查最差视角。** 首页在相同 1024 栅格给出第 2623 帧和该模型 LPIPS 最差五帧的参考、渲染和误差热图。相机 1068、1836、1699、3380、1389 的排序独立于历史最差五帧。另提供按历史最差视角固定的同位置局部图。[2623 局部](../figures/w3-2623-paired-detail.jpg) · [历史最差五帧的固定局部](../figures/w3-historical-tail5-local.jpg)

## 从导出文件重新渲染

在 Phase IV 工作树根目录执行。输入仅为资产导出目录中的 scene.json、cameras.npz 和完整 gaussians.ply，无需训练 checkpoint 或深度缓存。默认重开全部 22 个开发相机，可用 `--frames 2623` 指定相机。输出目录应为新目录。与冻结 PNG 对照时，附加 `--reference` 指向同栅格的参考渲染目录。

```bash
source scripts/truck/env.sh
raw="$FLY2TWIN_WORK/phase4_20261208"
module=study/phase4/2026-12-08/W_windsor/W3_final_assets
flock "$FLY2TWIN_WORK/environment/continuation/gpu.lock" \
  python -B "$module/render_asset.py" "$raw/w3_final_512_42_01/asset/export" \
    "$raw/w3_reopen_$(date +%Y%m%dT%H%M%S)" --width 1024 \
    --reference "$raw/w1_windsor_512_s42_r2/evaluation/ply-1024"
```

## 复建网页、模型和表面验收

独立入口从三份导出文件在 1024×576 栅格重新生成 22 图，和模块评价 PNG 逐通道最大差为 0 个 8-bit 等级。首次运行检测到默认按宽计算会得到 575 行，因尺寸断言退出。纠正为冻结栅格后，一次重复的读回子进程成功，外层监督进程提前退出 143，该次用于诊断。最终完整复验使用独立监督进程，入卡前计算进程数为 0，操作系统 wait 返回 0。[独占复验监督回执](formal_supervisor.json) [22 图读回回执](standalone_reopen.json)

第一条命令在新目录生成网页压缩模型并复跑两个真实 Chromium、解码、OBJ 射线及独立 PLY 读回。第二条命令可在已部署的服务停止后从保存的文件重新开启。浏览器地址为该机器的回环地址，从其他计算机可转发服务器端 8784 端口再打开。大型模型和 MP4 存放在服务器，Git 中保留可读的数值、图像和脚本。

```bash
source scripts/truck/env.sh
raw="$FLY2TWIN_WORK/phase4_20261208"
module=study/phase4/2026-12-08/W_windsor/W3_final_assets
bash "$module/verify_bundle.sh" "$raw/w1_windsor_512_s42_r2" \
  "$raw/w3_repeat_$(date +%Y%m%dT%H%M%S)" 18785
python -B -m scripts.reproduction.round2_serve --root "$raw/w3_final_512_42_01/showcase" --port 8784
```
