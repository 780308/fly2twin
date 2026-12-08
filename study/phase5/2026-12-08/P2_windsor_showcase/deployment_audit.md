# Windsor 公共部署审计

运行编号 `p2_windsor_01`。来源为冻结的 Phase IV 工作树 4466a02 及服务器 `w3_final_512_42_01`、`w1_windsor_512_s42_r2`，网格沿用 Phase II 的 `m7_video_01`。原始采集素材保留 SkySplat 作者发布链接。本轮计算发布格式、打包并验证送达，沿用原评价与训练。

| 项目 | 实际结果 |
|---|---|
| Pages | GitHub Pages 沿用 gh-pages 分支，独立前缀 `showcase/windsor/`，发布提交 `7c57ca5`。既有 weekly 子树前后 Git tree SHA 完全相同，为 `9e9587fc1215b609878a0e27894e495adb583030`。匿名浏览器实测旧周报 HTTP 200。 |
| 资产对象存储 | GitHub 的 LFS batch 对本公开 fork 拒绝上传。改用当前账户的 Sites R2 对象存储，HTTPS 提供 CORS、Range、整文件下载。研究仓库和 Pages 均只保存源码、展示材料及指纹。 |
| 本轮发布的 9 项 | 完整 Gaussian PLY、完整/均衡 SPZ、融合点云、原相机 NPZ、原路线 NPZ、原 MP4、表面 PLY、碰撞 OBJ。匿名下载 9/9 件，211,123,411 字节逐一与冻结原件 SHA-256 和长度一致。完整 PLY 为 166,047,451 字节，SHA-256 `24afea51395eec798cf17643523930126edfe7d6cb7d89954147f8abc90f62be`。 |
| 模型与呈现 | 浏览器使用完整 669,540 个 SH3 高斯的 14,680,319 字节 SPZ。原始模型、点云和视频保持服务器原件的字节身份。轻量网页相机 JSON 去除训练机 checkpoint 本地路径，将公开文件改指 HTTPS 原件；视角、位姿及工作单位沿用冻结设置。 |
| 站点交付 | 清点 84 个公开展示文件（另附清单），静态源文件检查无内部主机路径。用相同打包入口第二次构建，逐文件比较一致。 |
| 对象服务版本 | 源码提交 `2997650107e9d6bd71b97d5b760ed65cfa71e913`，最终公开部署 `appgdep_6b178c9077448191b1290becfca6ab60`。临时写入授权已撤销；读取对象不依赖当前会话。 |

### 复建与验证

从 Phase V 工作树根目录运行，给打包器使用新的输出目录。它使用上游工作树已有的展示器、配置和原始实验照片；网页源代码可以直接在浏览器中联网打开。

```bash
source scripts/truck/env.sh
module=study/phase5/2026-12-08/P2_windsor_showcase
python -B "$module/build_showcase.py" ../fly2twin_work /tmp/windsor-phase5-rebuild
(cd /tmp/windsor-phase5-rebuild && sha256sum -c site_files.sha256)
```

[页面与下载入口](public_links.md) · [匿名下载回执](public_download_receipt.json) · [浏览器验收](browser_validation.md) · [公开对象 SHA 清单](asset_manifest.json) · [页面文件 SHA 清单](site_files.sha256)。对象服务按文件哈希分块存储，`media_index.py` 根据冻结字节生成声明、`media_worker.js` 处理读取和范围请求、`upload_media.py` 用单次授权装载并从匿名读端重新计算 SHA。
