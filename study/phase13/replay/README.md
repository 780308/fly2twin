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
