# Windsor 后端对照

B 组的后端按前端验收决定。A 组复用 Phase II 的原有 VGGT、Gaussian、Mesh 及开发图重开结果。[前端门槛](../decision_protocol.md#windsor-训练选帧和相机筛查) · [Phase II 全链报告](../../../phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md)

A 使用 VGGT-1B 权重 SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`、392 像素输入和 16/12/4 的 13 个窗口。融合用共享尺度、最小多视图支持 2，得到 235,189 点。原 512 像素、seed 42、2,000 更新生成 662,865 个 Gaussian。22 张固定开发图在 A 自身去畸变域中，重开 PLY 后平均 PSNR 为 23.844 dB、SSIM 为 0.76356。碰撞 Mesh 116,346 面，有效射线命中 80,858/120,736（66.97%）。[深度与资产规格](../../../phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md) · [固定开发指标](../../../phase2/2026-12-01/M7_raw_video/asset_receipts/fixed_view_summary.json) · [Mesh 回执](../../../phase2/2026-12-01/M7_raw_video/asset_receipts/surface.json)

当前状态为等待前端验收。
