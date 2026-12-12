# 第九阶段独立复核

所有检查在 CPU 上读取冻结输入、逐点记录、USD 和交付包。此目录保存独立脚本与结果。输入运行和源码保持原状。

| 检查 | 独立回执 |
| --- | --- |
| T3 两组固定机位，从原始像素复算 | `t3_independent.json`、`t3_independent_{extra,legacy}_frames.json` |
| T2/T3 完整 PLY、可见深度点云和 USD 全 SH3 | `assets_independent.json`、`spz_independent.json` |
| 历史 126、严格与工程地图、栅格包络逐步净距 | `maps_independent.json`、`clearance_independent.json` |
| TUM 求解器配对、T0 原生、King’s Hall 原生、两个合成臂 | `motion_independent.json` |
| 两机位表面赋色原生对照、Isaac Sim 6 阳性和可见性控制 | `native_controls_independent.json`、`native_probe_007_independent.json`、`native_probe_008_independent.json` |
| 九楼两段原始 ROS 消息、逐像素和分窗验收 | `floor9_raw_independent.json`、`floor9_independent.json` |
| Outdoor1 三距离层逐点 NPZ、分段中心、弦长及历史角色敏感性 | `outdoor_independent.json`、`outdoor_raw_independent.json` |
| 交付包 HTTP 播放、机位、两个三维入口和哈希 | `delivery_003_independent.json`、`delivery_003_assets_independent.json`、`delivery_003_sha256.log` |

## 可手动复验

1. 从仓库根目录运行 `python3 -m http.server 8765 --bind 127.0.0.1 --directory ../fly2twin_work/phase9_completion_20261211/completion_delivery_003`。打开 `http://127.0.0.1:8765/`。
2. 进入 TUM 固定机位。选新增留出 070 的共同掩码误差、056 的中心放大、078 的深度。两个 91 帧划分均可选择。随后从两个三维链接切 T2/T3，移动视角并按 V。两链接分别读取初始化点云与本轮可见深度点云。
3. 回首页选「T3 自身深度 · 同步合成」，跳到 6.417 s。机位 094 的同一帧车体只剩 15/1,224 像素。切「完整 T3 · 同步合成」并跳到同一时间即可对照共同测量遮挡。King’s Hall 可从首页播放或进首轮页切俯视轨迹。两段 TUM 原生录像分别读取测量表面和两训练机位的 T3 局部赋色表面。
4. 九楼选高窗 40、低窗 35，确认两段时间留出的最大逐帧 P95。高窗 32 显示 0/19，低窗 37 可对照中心 16/58 与矫正左右目。Outdoor1 桥接滑杆比较 941、953、962，与留出 925、949、1060、1080 的结构支持对照。1060 显示受保护记录文字；结构证据为空。
5. 进入展示目录执行 `sha256sum -c artifacts.sha256`。本次读回 1,424/1,424 项通过。

## 核验边界

- T3 新增 91 帧与全部旧 453 帧的 RGB、深度文件各自无交集。相机最接近训练帧仅 28.95–64.12 ms。历史导航的 1,268 个输入深度中包含新增留出的 91 张。T0 彩色 TSDF 的融合依据为旧 362 张训练图。T3 五门的逐帧深度分母和分位数与原实施记录一致，LPIPS Alex 精确一致，PSNR 最大读回差 0.0000024 dB。
- 完整 T3 SH3 的每个 USD 坐标和 SH 系数与源 PLY 完全一致。对 USD NumPy `xyzw` 与 PLY `wxyz` 重新排序并归一后，四元数最大差 1.74×10⁻⁷。20 个物理 prim 的层、变换、属性和关系一致。Isaac Sim 6 探针 006 的立方体产生 89.2826% 可见像素变动，Gaussian 显隐差分为零。007 的同机位测量表面 RGB 标准差为 67.95，Gaussian 显隐仅 1/76,800 像素的最大通道差超过 12。008 换用 PathTracing 和显式 ParticleFieldEmissive 材质，实测表面 RGB 标准差 68.40，高斯显隐 0/76,800 像素变化。完整粒子原生视频的验收状态为 BLOCKED，原生表面赋色与同步合成可复查。
- 九楼厂家零偏移四门两窗均 0/4。外围两门的共同视场 0，时间和距离留出有残差及分母。Outdoor1 分段近/中/远分别为 15/112/156 对和 2/4/6 帧。分段近层支持不足，远层误差超过门限。排除五个已有历史角色并保持 1060 仅元数据检查后，中层余 91 对和 2 个独立有配对帧。晚段由分段训练重新三角化的几何与独立实测面没有配对。

Git 归档中的小回执与服务器 review_002 同源。独立复算脚本位于 [scripts/phase9/review_completion](../../../../../scripts/phase9/review_completion/)，Python 脚本根据脚本所在目录查找同级输入并在该目录写出结果。复跑时在 phase9_completion_20261211 下建立新 review 编号目录，将脚本复制到该目录后用相应隔离环境运行；浏览器脚本显式传入展示目录、Chromium 工具目录和新回执文件。[终版 003 浏览器操作](delivery_003_independent.json) · [迁移后重开 USD 及地图](delivery_003_assets_independent.json) · [完整 SPZ 逐行解压](spz_independent.json) · [Isaac 6 最后显隐试验](native_probe_008_independent.json)
