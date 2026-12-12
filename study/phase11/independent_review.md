# Phase XI 独立复核

## 图集、USD 和光学机位

从磁盘重开 H2、R0、M-RGB 的 C0、repack 和 C-res 共 9 套 USD。每套包含 601,282 个三角面，单位为米，Z 轴朝上。三组新 USD 与各自 C0 的顶点、面序、世界变换、7 个带碰撞 API 的 prim 和 13 个非外观依赖哈希一致。三个原生 C-res 静帧运行登记的资产哈希与实际重开的文件匹配。材质从本地贴图读取面变 UV，以 sRGB 纹理连接自发光输入。

对每个 repack 和 C-res 分别核对 460,870 张已赋色三角面的 1,382,610 个源投影顶点。USD UV 解码回原源像素的最大偏差为 0.000488 px（repack）和 0.000244 px（C-res）。从米制顶点和原训练相机重投影的最大偏差分别为 0.000700 px 和 0.000441 px，两项均低于 0.002 px 门槛。逐槽核对像素与两像素 gutter，逐面核对 140,412 个后备颜色，所有槽位和后备颜色均符合各自对照。

## 原生静帧复算

读取六臂共 138 张无机器人 PNG，逐张核对捕获回执、照片哈希、实际 Hydra view/projection 和原生渲染设置。独立解出光学相机，最大内参偏差为 0.00002086 px，最大 c2w 矩阵元素偏差为 6.66×10⁻¹⁶。用原始像素复算 378 个评分条目，PSNR 与主评分表一致，LPIPS 最大绝对偏差为 4.47×10⁻⁷。

| 固定 20 机位对照 | PSNR 变化 | 整图 LPIPS 变化 | 8 个固定 ROI LPIPS 变化 | 基线最差 4 帧 LPIPS 变化 | 原生整图门 |
| --- | ---: | ---: | ---: | ---: | --- |
| H2-res 对 M-GS-new | −0.0200 dB | −1.404% | −0.181% | −0.784% | 未通过 |
| R0-res 对 M-GS-old | −0.0166 dB | −0.050% | +0.724% | +0.289% | 未通过 |
| RGB-res 对 M-RGB | −0.0685 dB | −2.438% | −0.911% | −1.254% | 未通过 |

## C-color 补充复核

读取 H2-color、RGB-color 及其 C0 的 92 张截图，重算 252 个评分条目。最大 LPIPS 绝对差为 2.38×10⁻⁷，PSNR 与主评分表一致。H2 和 RGB 套件的整图变化分别为 +0.1214 dB／LPIPS −1.351% 和 +0.0794 dB／LPIPS −1.221%，均未达到原生门槛。

C-color 重新保存了二进制视觉层。导出为 USDA 文本后，所有 authored opinions 与对应 C0 逐字节相同，实际材质、几何、UV 和碰撞层均已重开核对。按登记的有界线性 RGB 增益重新渲染每套 15,042,912 个槽位与 gutter 像素，结果与实际图集逐位相同。另有 1,734,304 个槽外像素完整保留。[C-color 复核数值](evidence/independent_color_review.json)

本节验证了转换资产的几何、着色身份和原生静帧评分。轮地物理实走、影片时序和打包校验采用各自交付回执。原生评分来自冻结开发机位，三个训练诊断机位独立列账。[复核数值](evidence/independent_review.json)

```bash
source scripts/phase11/env.sh
taskset -c 16-23 env CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.phase11.independent_review \
  --work "$work" --output study/phase11/evidence/independent_review.json
taskset -c 16-23 env CUDA_VISIBLE_DEVICES="" "$py" -u -m scripts.phase11.independent_review --color \
  --work "$work" --output study/phase11/evidence/independent_color_review.json
```

## 续训、影片与交付

- [模型独立复算](pipeline_model_review.md)核验两种渲染策略、两条 52k 训练序列、输出及光轴深度。两次继续训练均未晋级。
- [影片独立复核](film_review.md)核验实际 USD、逐帧 PNG、全片解码与原照片同模式复跑。静帧独立复算覆盖 C-res 和 C-color。C-source 使用同一原生评分器，另有 USD 重开与 CPU 表面诊断。
- [线上浏览器记录](evidence/native/browser.txt)覆盖 375 和 1280 px 宽度的四项点击播放。四条 MP4 按范围取回重组后 SHA-256 均与发布文件相同，另验 206 并完整解码。本地离线页也以两种宽度检查四项播放。完整性与播放均不代替画质验收。
