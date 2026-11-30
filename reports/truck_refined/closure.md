# Truck 正式外观与展示验收

**主展示 E 选 D-vggt-15000，保留 A-vggt-15000 为备选。** 在同一批 31 个固定开发视角中，D 的 PSNR 中位数为 20.68 dB，超过 A 的 18.72 dB；SSIM 均值从 0.7294 升至 0.7604。D 的第 248 帧却出现严重近景遮挡，A 在相同输入像素仍能分辨车身。观看采集末段时，两份成品应配合复查。[预登记选型规则](experiment_plan.md) · [前端证据和原始视频状态](frontend.md)

## 同图比较与取舍

- A、B、D 各自完整注册 251 张相同 JPEG。220 个训练 ID、31 个开发 ID、来源文件字节、评估像素、后端、训练步数和随机种子均已固定。稀疏 SfM 使用 251 张图确定相机，公开 A 相机也是既有全图求解结果。融合深度和训练外观只使用 220 张训练图。开发集用于跟踪和选型，独立审查复用该开发集。[划分](../../../fly2twin_work/data/prepared/D/selection.json) · [D 训练配置](../../../fly2twin_work/truck/runs/D-vggt-15000/train/config.json)
- B 的全局映射在连续画面间出现三个约 149–169° 翻转。D 固定 B 的特征和验证后匹配，改用增量映射，三处跳变均消失。以 A 为参考、仅用训练相机求相似变换，D 开发相机中心中位差 0.00149 个 A 工作单位，完整相机朝向的旋转角中位差 0.0449°。B 保留作失败对照。[相机分析和原图](frontend.md)
- D 对 A 的 31 帧配对中改善 25 帧，PSNR 配对差的均值 +1.342 dB，中位数 +1.496 dB。两组 PSNR 中位数的差为 +1.966 dB，SSIM 均值差 +0.0310，超过预登记的 +0.3 dB 与可接受最多 0.005 的 SSIM 均值下降。D 的正式终点直接复用为 E。PLY 重开重新渲染 31/31 个视角，最差单帧平均绝对通道差为 0.000765 个 8 位色阶。[A 逐视角](../../../fly2twin_work/truck/runs/A-vggt-15000/evaluation/final/views.csv) · [D 逐视角](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/final/views.csv) · [PLY 重开差值](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/ply/reload.json)
- B 中相对 A 朝向相差超过 90° 的 8 个开发 ID 为 72、80、88、96、104、232、240、248。换用 D 后这 8 帧中 7 帧改善，平均 +4.62 dB；其余 23 帧中 21 帧改善，平均 +3.65 dB。更换相机会同时改变深度与稀疏点的配准、融合初始化及训练收敛。该比较测量整条重建流程对前端切换的响应。[B 逐视角](../../../fly2twin_work/truck/runs/B-vggt-15000/evaluation/final/views.csv) · [D 逐视角](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/final/views.csv)
- 在经过同一激光裁剪和相似 ICP 的融合初始化点云上，5 mm F-score 为 A 2.880%、D 2.836%。D 的 precision 13.89%、recall 1.58%。E 的依据是同域开发外观和连续相机路径。几何指标保留其各自的对象、单位与分母。[A 双向几何结果](../../../fly2twin_work/truck/A/laser/vggt-1b/summary.json) · [D 双向几何结果](../../../fly2twin_work/truck/D/laser/vggt-1b/summary.json)

## 固定视角的局部失真

D 的第 32 帧可辨车门、木质货厢与地砖，24.59 dB。第 168 帧保留木板、轮胎和车门字样，20.68 dB。最差第 248 帧中，大片近景灰雾遮住整车，PSNR 11.36 dB、SSIM 0.4623、LPIPS 0.7665，整幅 alpha 均高于 0.5。同帧 A 的车窗、车厢和前轮仍可辨，雾状条纹横过车身，14.27 dB、0.6107、0.3976。A 的最差第 112 帧（12.94 dB）也有背景外墙和树叶的漂浮失真。B 的最差第 232 帧（约 8.05 dB）车头结构破碎。以上均保留实际目标 RGB、预测 RGB 与误差图。[D 最佳 32](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/final/32-pair.jpg) · [D 中位 168](../../../fly2twin_work/truck/runs/D-vggt-15000/evaluation/final/168-pair.jpg) · [A 与 D 同帧 248](../../../fly2twin_work/truck/D_review_vggt/tail/fixed.jpg) · [A 最差 112](../../../fly2twin_work/truck/runs/A-vggt-15000/evaluation/final/112-pair.jpg) · [B 最差 232](../../../fly2twin_work/truck/runs/B-vggt-15000/evaluation/final/232-pair.jpg)

## 漫游中如何找到第 248 帧附近

从 A、D 两个 H.264 成片分别解码，读取各自 `frames.npz` 的左右训练相机 ID 和插值比例。前 24 秒沿训练相机取样，后 6 秒从中段开始侧移。下表时间属于导出的 24 fps 漫游。[六个时刻的左右并排实帧](../../../fly2twin_work/truck/D_review_vggt/tail/tail.jpg) · [相机锚点和逐帧深度/透明度](../../../fly2twin_work/truck/D_review_vggt/tail/comparison.json)

| 成片时间 / 帧号 | 同时观察 A 与 D 的结果 |
|---|---|
| 21.67 s / 520 与 22.67 s / 544 | 两者车头、车灯与路面清楚。 |
| 23.33 s / 560 | A 的右半画面出现红灰色大斑，挡住驾驶室。D 车厢、车门和前轮仍能辨认。 |
| 23.67 s / 568 | 两组画面下部都有灰雾。D 的车厢下缘与前轮附近被遮。此帧在训练 ID 247→249 之间，比例 0.334。 |
| 23.71 s / 569 | 插值比例 0.715。D 车头右上方与前轮仍有灰绿色浮斑；A 的前轮前方也有较小斑块。 |
| 23.96 s / 575 | 采集段末帧，两者重新显示完整车身。 |

固定机位 248 的 D 渲染比相邻两张漫游插值帧遮挡更重。末段遮挡随视角明显变化，复查此处可参考 A。第 23.33 秒的同帧对照说明，只看单幅最差视角也会误判整段的两组表现。[D 漫游](../../../fly2twin_work/truck/runs/D-vggt-15000/video/walkthrough.mp4) · [A 漫游](../../../fly2twin_work/truck/runs/A-vggt-15000/video/walkthrough.mp4)

## 训练预算、评分和独立复算

正式 15k 的每组均有 31/31 个开发视角，每张等权。PSNR 单位为 dB，LPIPS 取 AlexNet。每组列末的链接可逐图检查独立 PNG 评分与交付值。C-stills 输入为官网 251 张采样 JPG，独立去畸变，评价为 640×354。它的每帧索引对应官网采样照片，视频帧号、原始解码 PTS 仍空。A、B、D 共用 640×357 网格，C-stills 分数仅在自身网格内解释。[C-stills 有效像素](../../../fly2twin_work/truck/C-stills_review/undistortion_domain.json)

| 正式路线 | 2k / 4k / 15k PSNR 均值 | 15k PSNR 中位 | SSIM 均值 / 中位 | LPIPS 均值 / 中位 | 独立逐帧 |
|---|---:|---:|---:|---:|---|
| A 公开相机 | 17.29 / 17.76 / 18.43 | 18.72 | 0.7294 / 0.7253 | 0.2211 / 0.2114 | [31 帧](../../../fly2twin_work/truck/A_review_vggt/final/recomputed_views.csv) |
| B 全局映射 | 15.20 / 15.49 / 15.87 | 16.09 | 0.6137 / 0.6224 | 0.3796 / 0.3135 | [31 帧](../../../fly2twin_work/truck/B_review_vggt/final/recomputed_views.csv) |
| **D 增量映射 → E** | **18.17 / 19.03 / 19.77** | **20.68** | **0.7604 / 0.7580** | **0.1799 / 0.1435** | [31 帧](../../../fly2twin_work/truck/D_review_vggt/final/recomputed_views.csv) |
| C-stills（独立域） | 16.94 / 17.73 / 18.27 | 18.06 | 0.7205 / 0.7236 | 0.2257 / 0.2121 | [31 帧](../../../fly2twin_work/truck/C-stills_review_vggt/final/recomputed_views.csv) |

四组各核对 2k、4k、15k 检查点和最终 PLY 重开的 31 幅图，共 496 幅。评估时重新读取目标 JPEG，按 `INTER_AREA` 缩放，逐通道从保存的 8 位 PNG 重算 PSNR。SSIM 重新用 SciPy 可分离 11×11 高斯窗；A/B/D 每幅 228,480 像素和 218,610 个有效中心，C-stills 每幅 226,560 像素和 216,720 个有效中心。PNG 重算与交付的浮点 PSNR/SSIM 最大绝对差分别为 0.001572 dB 和 0.000642。CPU 上显式线性变换到 [−1,1] 输入 AlexNet，496 幅逐图 LPIPS 与交付 GPU 结果最大绝对差 0.00007362。[复算实现](../../scripts/truck/frontend_review.py) · [A](../../../fly2twin_work/truck/A_review_vggt) · [B](../../../fly2twin_work/truck/B_review_vggt) · [D](../../../fly2twin_work/truck/D_review_vggt) · [C-stills](../../../fly2twin_work/truck/C-stills_review_vggt)

另逐窗口读取四组正式 VGGT `prediction.npz` 的帧 ID。每组 18 窗、每窗 16 帧，288 次输入的并集恰为 220 张训练图，开发集交集为零。四组权重 SHA-256 均为 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`。逐图优化访问计数之和每组均为 15,000，每图 68 或 69 次。用输出的工作系点、原 COLMAP 的观测关联与相机光轴，穷举得到 A/B/D/C-stills 的正训练观测数分别为 946,599、205,347、200,461、204,040，工作系中位 optical-z 均为 2.0。[A 输入与尺度](../../../fly2twin_work/truck/A_review_vggt/protocol.json) · [B](../../../fly2twin_work/truck/B_review_vggt/protocol.json) · [D](../../../fly2twin_work/truck/D_review_vggt/protocol.json) · [C-stills](../../../fly2twin_work/truck/C-stills_review_vggt/protocol.json)

C-stills 最差 112 帧的车厢仍成形，后方墙面和树冠变成大片模糊区域（13.62 dB）；中位 248 帧保留车身侧面与前轮（18.06 dB）；最佳 192 帧能辨车尾灯及尾门木板（22.93 dB）。它提供独立发布照片处理链的证据。官方完整 MP4 的字节身份和逐帧 PTS 仍待实际原片可读时验证。[112 帧](../../../fly2twin_work/truck/runs/C-stills-vggt-15000/evaluation/final/112-pair.jpg) · [248 帧](../../../fly2twin_work/truck/runs/C-stills-vggt-15000/evaluation/final/248-pair.jpg) · [192 帧](../../../fly2twin_work/truck/runs/C-stills-vggt-15000/evaluation/final/192-pair.jpg) · [C 原片来源排查](../../../fly2twin_work/truck/C_status/sources_checked.json)

## 浏览器签收

从实际展示首页打开三份场景，用 Chromium 的 SwiftShader WebGL 固定 SH3 高档。浏览器加载完成后读取渲染器高斯数，重新获取实际 SPZ 字节并核对 SHA-256，再按 W 前移。另在首页用 HTML5 video 把实际 MP4 跳转到 10 秒，并从视频画布取像素；三份时长均为 30 秒，均正常解码非单色画面，页面异常数均为零。这一轮核验加载、绘制、键盘运动和视频定位；测试设备为软件渲染器，交互帧率需在目标硬件测量。[复现脚本](../../scripts/truck/frontend_browser.cjs)

| 场景 | 实取高斯数 / SPZ 字节 | 相机前移（工作单位） | 截图平均绝对通道变化（0–255） | 视频像素 | 签收证据 |
|---|---:|---:|---:|---:|---|
| A 备选 | 742,216 / 18,031,915 | 0.07898 | 21.03 | 960×536 | [浏览器记录](../../../fly2twin_work/truck/A_review_vggt/playback/browser.json) |
| **D → E** | **1,117,101 / 26,875,536** | **0.07898** | **21.48** | **960×536** | [浏览器记录](../../../fly2twin_work/truck/D_review_vggt/browser/browser.json) · [车头初始视角](../../../fly2twin_work/truck/D_review_vggt/browser/reference.png) · [前移](../../../fly2twin_work/truck/D_review_vggt/browser/forward.png) |
| C-stills | 633,289 / 15,303,175 | 0.07898 | 12.63 | 960×532 | [浏览器记录](../../../fly2twin_work/truck/C-stills_review_vggt/browser/browser.json) · [侧面初始视角](../../../fly2twin_work/truck/C-stills_review_vggt/browser/reference.png) · [前移](../../../fly2twin_work/truck/C-stills_review_vggt/browser/forward.png) |

E 的静态碰撞 OBJ 已在几何报告中单独评价。重开后 119,999 个三角形、13,973 条边界边和 66 个连通分量。使用时应保留实际观测空洞，尤其是开发图上方条带的射线命中率只有 19.36%。本次验收覆盖已采集区域的局部射线查询；机器人连续导航、自由空间净空及闭合物理碰撞需额外实测。[网格与查询诊断](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/asset.json) · [几何评价](geometry.md)

在工作树中重做独立审查，保持展厅服务运行在本机 8767 端口。官方原片恢复后可从前端章节的 C 命令接续。

```bash
source scripts/truck/env.sh
for g in A B D C-stills; do
  p="$FLY2TWIN_WORK/data/prepared/$g"
  run="$TRUCK_WORK/runs/${g}-vggt-15000"
  out="$TRUCK_WORK/${g}_review_vggt"
  python -m scripts.truck.frontend_review "$p" "$out" --appearance "$run" --verify-windows "$TRUCK_WORK/$g/depth/vggt-1b"
  python -m scripts.truck.frontend_review "$p" "$out" --appearance "$run" --all-stages --lpips
done
python -m scripts.truck.frontend_tail "$TRUCK_WORK/runs" "$TRUCK_WORK/D_review_vggt/tail"
for g in D C-stills; do
  node scripts/truck/frontend_browser.cjs "${g}-vggt-15000" "$TRUCK_WORK/${g}_review_vggt/browser"
done
```
