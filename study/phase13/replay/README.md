# 离线查看页

保留 `study/phase13` 目录结构，用浏览器直接打开 [index.html](index.html)。GitHub 源码页只显示文本，取回后本地打开。无需服务、联网、登录或显卡。浏览器需支持 JavaScript、WebP、H.264。若视频解码不可用，用系统播放器打开 [MP4](../media/fr1_onboard.mp4)。从 3.433 秒开始定位桌沿，可以点「起步」回到开头。

1. **同刻轮驱**用视频下方的时间条看一条真实仿真轨迹的三种离线回放。切到 1124，转向时三路相邻帧变化均达最大。没有同位实拍。
2. **实拍检索**可筛选 A 首位失败且 C 首位命中的样本。先看 `confirm_007`，再看 `024` 与 `027` 的误差离 0.5 m 有多远。100 张同位姿拼图均按实拍、A、B、C 排列，每小图 360×270。12 个读数例在原分辨率每隔四像素取一条深度，点击任一图可核对同一束光线。B 和 A 首交相同。查表用 640×480 的全量评分。
3. **路径争议**的「直段与绕路」会跳到 ICL 的 `s2-08`。同时保留指定中心线、栅格路径和 D 端点桥接。所有 192 条均来自冻结清单，同一候选两次复测未重复计数。再看「低障与停车朝向」和「底盘静态侵入」。
4. **低处盲区**只报告实际轮驱后按同一个相机重开的结果。ICL 深度参考来自独立几何。实拍房间没有同步低位真值。

[数据生成](../../../scripts/phase13/replay.py) 检查导出来源与实际 RGB 摘要、实测/预测深度共同有效数、每一路径的两次决定和原始折线。WebP 由 FFmpeg 做等比缩小和拼排。[来源摘要](sources.json)逐张对应，用 [CSV](../visual/README.md) 复核分母。页内只访问本地相对文件。**署名与许可**见 [数据来源](../external.md)，含 Sturm 等、Handa 等及独立客厅模型作者 Jaime Vives Piqueres。

服务器重生静态数据和检查可使用 [环境说明](../reproduce.md) 中的 `W`、`PY`、`BASE`，已随库保存的页面本身无需重生。输出放全新目录，不覆盖签收件。

```bash
"$PY" -B -m scripts.phase13.replay --root "$W" --out "$W/ops/replay_repeat"
cmp "$W/ops/replay_repeat/data.js" study/phase13/replay/data.js
export NODE_PATH="$BASE/fly2twin_work/progress/.browser/node_modules"
export CHROME="$BASE/fly2twin_work/progress/.browser/cft/chrome-headless-shell-linux64/chrome-headless-shell"
NODE="$BASE/fly2twin_work/environment/native/lib/python3.11/site-packages/nodejs_wheel/bin/node"
"$NODE" scripts/phase13/replay_check.cjs "$W/ops/browser_repeat"
```

[浏览器实测](checks.json) 在断网模式用 Chromium 131，以 1320×950、390×844 两个视口启动，验证影片有画面、5 处定位、播放推进、切页暂停、3 个确认增益样本、26 个开发无候选、空筛选、100 个相机、12 个深度例与全部 192 条路径。桌面检查额外解码全部 WebP。首次检查要求网页读取跨文件视频像素，浏览器按本地文件隔离规则拒绝。改为从测试驱动取得屏幕截图验证画面，保留默认隔离。测试与原始影像均未启用网络服务。屏幕证据在 `ops/browser_002/browser`。

[回到研究结论](../README.md)

## 可直接阅读的整包

服务器目录为 `/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/delivery/reading_001`。一并取回 `Fly2Twin-Phase13.zip` 和 `SHA256SUMS`。解压后双击 **`Fly2Twin-Phase13/index.html`**。首页可以播放、按机位找画面、选择一条路径，或进入六章课程。流程图上方可勾选按原尺寸展开。离线页中的外部论文与上游代码链接仅在主动点击时需要联网。

```bash
# 在有权访问服务器的工作站新目录中运行
set -euo pipefail
: "${HOST:?请先设置服务器 SSH 别名}"
d=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/delivery/reading_001
rsync -avP "$HOST:$d/Fly2Twin-Phase13.zip" "$HOST:$d/SHA256SUMS" .
sha256sum -c SHA256SUMS
unzip Fly2Twin-Phase13.zip
cd Fly2Twin-Phase13
sha256sum --quiet -c SHA256SUMS
python3 -B -m scripts.phase13.lesson pixel
```

`REVISION.txt` 是 Git 快照，外层 `summary.json` 记录 ZIP 大小和 SHA。此阅读包包含原始 Markdown、公开轻量证据、相关代码、影片、预渲染的 SVG 和独立 HTML 阅读页。大文件见[服务器资产说明](../artifacts.md)。阅读包仅供查看与五个短练习。完整实验需要研究仓库、Git 历史、输入和既有环境。

### 服务器重建与断网检查

在[手册第 2 节](../reproduce.md)的变量基础上，使用本机现有 Python-Markdown、Node、Playwright 和 VS Code 的 Mermaid 模块。`MER` 为已验证的扩展目录，扩展升级后需重新定位到含单个 `mermaid.core-*.js` 文件和依赖的同一目录。渲染时模块请求由 Playwright 从本地文件满足，包内只交付图和项目自行编写的查看逻辑。使用已提交的代码和正文。

```bash
export NODE_PATH="$BASE/fly2twin_work/progress/.browser/node_modules"
export CHROME="$BASE/fly2twin_work/progress/.browser/cft/chrome-headless-shell-linux64/chrome-headless-shell"
export NODE="$BASE/fly2twin_work/environment/native/lib/python3.11/site-packages/nodejs_wheel/bin/node"
export MER="$HOME/.vscode-server/bin/88e44fa0e00b08f7758b4f6d05632e4fd5e4df6f/extensions/markdown-language-features/markdown-editor-out"
"$PY" -B -m scripts.phase13.reader --out "$work/export" --revision HEAD
unzip -q "$work/export/Fly2Twin-Phase13.zip" -d "$work/unpacked"
copy="$work/unpacked/Fly2Twin-Phase13"
"$NODE" scripts/phase13/reader/check.cjs "$copy" "$work/page_test"
(cd "$copy" && "$NODE" scripts/phase13/replay_check.cjs "$work/player_test")
```

预验 `ops/book_003` 从提交 `3835d69` 的材料制作，断网检查 36 页、11 张预渲染图、64 张表，两个视口分别检查 1,527 个本地资源或链接和 49 个锚点。第 2 章图宽从 306 px 展开至 1,520 px 后可滚至右端。最终正文增加本节，实际计数请看 `ops/book_release_001/reader/reader.json`。[查看器生成](../../../scripts/phase13/reader/__main__.py) · [浏览器核验](../../../scripts/phase13/reader/check.cjs)
