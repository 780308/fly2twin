# Fly2Twin · TUM 房间重建与机器人巡检

[直接播放四段影片](https://780308.github.io/fly2twin/showcase/phase11/) · [流程图与教学说明](../../docs/pipeline/phase11_pipeline.md) · [交叉实验与影片验收](results.md) · [复现实验](reproduce.md)

从完整高斯转到单源纹理表面时，历史模型的感知优势大幅缩小。沿着相同路线跑完了新的照片校色片和原纹理控制片。校色让 20 个固定机位的感知误差下降 1.22%，原生画质门要求下降至少 10% 或满足另一组 PSNR 条件。保留 M-RGB 主片。网页可切换到本轮同步对照，开头与转场均保留。

| 项目 | 状态 | 实测内容 |
|---|---|---|
| 完整模型画质 | PARTIAL | 182 机位，抗锯齿与两条 52k 续训均未超过 H2 50k。[模型报告](model.md) |
| 外观转换 | PARTIAL | 全分辨率槽、校色和重新选源均完成实测，局部有效。[分段诊断](diagnostics.md) |
| 原生影片 | PARTIAL | 新片 602 帧全解码，起步有闪变，保留原片。[影片复核](film_review.md) |
| 视觉与碰撞 | PARTIAL | 7486 条轮地接触均有局部表面，绝对高度差 P90 24.25 mm。[逐格数据](pipeline_visual_physics.json) |
| 物理运动 | PASS | 1.517112 m，连续净距至少 14.51 cm，零非支撑碰撞。 |
| 流程图 | PASS | 三张图与分模块说明，附受控画面。 |
| 可访问交付 | PASS | 四片支持浏览器播放。离线包附 1080p 原片、完整 SH3 PLY、USD、相机与物理账本。[清单](delivery.json) |

[冻结协议](protocol.md) · [输入身份](baseline.json) · [资源预算](budget.json) · [实验登记](experiment_registry.csv) · [独立复核](independent_review.md) · [模型复算](pipeline_model_review.md)

## 为什么还会出现大色块

同一机位看暖气片，单独改变来源分配能减轻部分色块。换到桌边遮挡区域，若干细节又发生退化。下图使用同一光学相机，完整图和裁剪都保留原有缺面。[反例](evidence/native/source-scores_extra_070_comparison.webp)

![暖气片同机位原生对照](evidence/native/source-scores_extra_056_comparison.webp)
