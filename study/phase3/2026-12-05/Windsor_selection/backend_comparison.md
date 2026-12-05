# Windsor 后端对照

**前端未放行 B，保留 A。** 相邻共享 Track P10 提升 1.79%，中位下降 0.40%，未达到至少一项提升 5% 的预设要求。B 的 VGGT 推理、融合、Gaussian 训练、固定开发渲染、LPIPS、Mesh 和漫游没有新增结果，本轮不具备 A/B 后端收益估计。[前端结果](camera_comparison.md) · [决策协议](../decision_protocol.md#windsor-训练选帧和相机筛查)

A 复用 Phase II 产物，使用 VGGT-1B 权重 SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`、392 像素输入和 16/12/4 的 13 个窗口。共享尺度融合的最小多视图支持为 2，得到 235,189 点。Gaussian 使用 512 像素宽度、seed 42、2,000 次更新，导出 662,865 个 Gaussian。22 张固定开发图在 A 自身去畸变像素域中，重开 PLY 的平均 PSNR 为 23.844 dB、SSIM 为 0.76356。碰撞 Mesh 有 116,346 面，开发相机射线命中 80,858/120,736（66.97%）。[Phase II 全链报告](../../../phase2/2026-12-01/M7_raw_video/M7_raw_video_full_pipeline.md) · [固定开发指标](../../../phase2/2026-12-01/M7_raw_video/asset_receipts/fixed_view_summary.json) · [Mesh 回执](../../../phase2/2026-12-01/M7_raw_video/asset_receipts/surface.json)
