# 无登录浏览器验收

运行 `p2_windsor_01/browser_01` 使用全新 Chromium context，初始 cookies 数为 0。测试直接打开 GitHub Pages 的生产 HTTPS 地址，以 SwiftShader 绘图。两张训练对照图中的首图成功解码，首页包含七项下载和哈希清单。打开 30 秒 640×360 的漫游并定位到 20 秒。独立 HTTP Range 检查请求第 2–33 字节，得到 206 和正确的 32 字节，视频总长 7,190,045 字节。

交互查看器下载的 14,680,319 字节 SPZ 与本机正式模型转换件 SHA-256 一致，渲染 669,540 个 Gaussian，按 W 后位置发生变化。按 V 切换到融合点云，浏览器收到的 PLY 与原件 SHA 一致。另一页面读入 116,346 个三角面，完成线框切换和一次有效的网格命中查询。该次 Chromium 验收页面错误与 HTTP 错误均为 0；旧周报仍返回 200。完整数值和相机位置见 [回执](browser_receipt.json)，对应 [Gaussian 实屏](browser_gaussian.jpg) 与 [网格实屏](browser_surface.jpg)。

复核入口 [verify_public.cjs](verify_public.cjs) 接受已有 Playwright 浏览器环境目录和一个新的输出目录。输出含 4 张实屏和 report.json。独立科学评价沿用 Phase IV 从完整 PLY 重开得到的 22 个固定相机结果。
