# RGB C-color 原生影片独立复核

RGB C-color 完成了 602 帧原生轮驱录像，机器人重复了 M-RGB 的同一条实测路线，运动、接触日志、逐帧光学相机与基线精确对上。候选在 20 个无机器人开发机位的整图平均 PSNR 提高 **0.079 dB**，LPIPS 下降 **1.22%**，低于冻结的原生画质门。候选在影片 tick 4 出现可见地板闪变，因此保留 Phase X 的 M-RGB 主片，将 C-color 完整片作为本轮对照。 [独立复核回执](evidence/surface/film_rgb_color_review.json) · [同 tick 关键帧](evidence/surface/film_selected_ticks.webp)

## 场景与轮驱证据

OpenUSD 独立重开了 M-RGB C0 和 RGB C-color 两个组合场景。实际读回包含相同的 601,282 个面、顶点和逐角 UV，材质仍从同尺寸 4096 × 4096 的 sRGB 纹理接入自发光输入。候选用训练重叠拟合后的新纹理，`appearance.png` 和 `survey_visual.usdc` 的字节哈希变化。碰撞、动态刚体、路线、控制参数、三态代价图及其余文件哈希保持一致。现场记录的 `case_spec.json`、`physics_validation.json` 中的资产哈希与重开包逐项一致。 [USD 重开](evidence/surface/usd_readback.json) · [资产及录制身份](evidence/surface/film_rgb_color_review.json)

| 独立复算项 | 两臂结果 |
| --- | ---: |
| PhysX 解算记录 | 2,408 个 tick，120 Hz |
| 实走平面路线 | 1.517112 m |
| 跟踪 RMSE | 6.055 mm |
| 终点距离误差 | 13.800 mm |
| 最小地图扫掠净距 | 145.092 mm |
| 最后半秒峰值速度 | 0.778 mm/s |
| 保护停车／非支撑碰撞 | 0／0 |

读取原生轨迹逐点复算了路程、跟踪误差、终点误差和净距。轮地接触、轨迹、刚体姿态三份原始日志与 M-RGB C0 的 SHA-256 分别相同。每帧机器人本体和可见各连杆均匹配同一解算 tick，实际 Hydra view/projection、焦距、镜头编号和记录的公共成像设置逐帧相同。基线运行采用 `record`，候选采用 `record-only`。后者跳过正式录像前的开发视角抓帧，两种模式进入同一个 `FilmPatrol.run_real_room()` 执行物理解算，并保留开头与停车阶段。 [复查脚本](../../scripts/phase11/surface/film_review.py) · [原生取帧入口](../../scripts/phase10/film/record.py)

## 完整时间轴与起步闪变

分别校验了 602 张无损 PNG 的文件哈希并逐张解码，覆盖 tick 0 至 2404，每隔 4 个解算 tick 记录一帧。两臂同 tick 的整图颜色差平均为 3.117 个 8 位 RGB 级，最大值发生在 tick 4，达到 9.116。这个差值用来描述画面改变程度；影片相机没有同 tick 的原始 TUM 照片作为画质真值。 [602 个同 tick 配对](evidence/surface/film_same_tick.csv)

| 固定光学相机的相邻帧指标 | M-RGB C0 | RGB C-color |
| --- | ---: | ---: |
| tick 0→4 RGB MAE，122,416 个采样像素 | 0.24495 | **3.99882** |
| tick 0→4 任一通道变化 >12 的像素 | 0.287% | **8.869%** |
| 491 个固定相机对的平均 RGB MAE | 0.03632 | 0.04338 |
| 491 个固定相机对的 RGB MAE P95 | 0.08672 | 0.03805 |

固定相机时序在实际 Hydra 相机矩阵相同的相邻两帧上计算。区域使用共同的、训练支持且已赋纹理的 TSDF 射线，每轴每四个像素采一点，去除两帧机器人包围框与 32 像素余量。110 个变化相机的相邻帧只做同 tick 跨臂比较。候选第 2 帧的地板和椅背附近出现局部浅色闪变，之后 4→8 和 8→12 的 MAE 依次衰减至 1.676 和 0.729。 [逐帧固定相机时序](evidence/surface/film_fixed_camera.csv) · [起步与停车见证图](evidence/surface/film_selected_ticks.webp)

tick 0 内部的同相机复位控制提供了更接近触发点的证据。候选在恢复机器人可见和切回路线灯时，相对主帧的环境 MAE 分别为 0.063 和 0.068。恢复房间可见性的控制帧则跳至 15.670，52.71% 的采样像素有任一通道改变超过 12。Phase X H2 出现同一阶段的跳变，房间恢复 MAE 为 18.036。历史 M-RGB 对应房间恢复仅为 0.197。已有证据将检查范围缩小到隐藏／恢复房间之后的取帧与渲染状态。 [起步控制读回](evidence/surface/film_start_controls.json)

tick 412、416、420 的移动镜头采用每个 tick 相同构图。候选的板面颜色略调，416 附近地板的阶梯状接缝和右侧边缘缺面仍可见。最后取帧 tick 2404 为停车阶段，机器人及其与房间表面的遮挡位置和 C0 一致。 [移动镜头地板同区裁切](evidence/surface/film_floor_crop.webp)

## 同录制模式的 M-RGB 控制

使用完全相同的历史 C0 资产重新执行 `record-only`，将 M-RGB 控制和 RGB C-color 候选的起步条件对齐。两臂使用相同公共渲染配置、相机矩阵和取帧布局，在前四帧使用同一批 122,416 个有效环境采样点。 [同模式早期控制](evidence/surface/film_matched_start.json)

| 对照 | tick 0→4 MAE | tick 0→4 变化 >12 像素占比 | tick 4→8 MAE | tick 8→12 MAE | tick 0 到房间恢复 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase X M-RGB `record` | 0.245 | 0.287% | 0.239 | 0.207 | 0.197 |
| 本轮 M-RGB C0 `record-only` | **7.572** | **16.635%** | 3.346 | 1.490 | 17.778 |
| 本轮 RGB C-color `record-only` | 3.999 | 8.869% | 1.676 | 0.729 | 15.670 |

C0 原资产也复现了闪变，且这次闪变幅度高于 C-color。该现象可在原纹理上发生，证据支持进一步检查房间可见性恢复后的原生渲染暂态，以及正式录像前后的状态继承。当前有一次同模式控制和一次同模式候选，观察到的幅度差仍受每次进程状态和采样历史影响。

控制完成全程后，独立重开其命令实际引用的 Phase X 发布场景，验证了控制与候选使用同一代码清单和 Isaac 镜像。两臂各 602 张 PNG 全部校验 SHA-256 并解码，原始轨迹、接触、刚体三份日志哈希仍相同，逐帧光学和物理位姿相等。491 个同光学相邻对中，C0 控制及 C-color 的平均环境 MAE 分别为 0.05871 和 0.04338，P95 为 0.04306 和 0.03805，仅为敏感性检查的去首对均值为 0.04337 和 0.03530。实际交付评价始终保留首对。相对同模式控制，两臂最大同 tick 颜色差仍在第 2 帧，MAE 10.481，任一通道颜色差 >12 的像素占比为 23.43%。 [同模式完整回执](evidence/surface/film_matched_rgb_color_review.json) · [逐帧时序](evidence/surface/film_matched_fixed_camera.csv) · [同 tick 像素差](evidence/surface/film_matched_same_tick.csv) · [同模式见证图](evidence/surface/film_matched_selected_ticks.webp)

## MP4 读回

独立执行 FFprobe 读时间戳和 FFmpeg `-xerror` 完整解码。两份 clean MP4 都有 602 帧 1920 × 1080 的 H.264 YUV420P 视频，30 FPS，总时长 20.066667 秒，首帧 PTS 为 0，末帧为 20.033333 秒。逐帧 PTS 对 30 Hz 网格的最大误差小于 0.334 微秒。RGB C-color clean 文件 5,143,281 字节，SHA-256 `811e4261c5378609a44f2ccfc0df68a9a6e04f9421d737edca218c5e9eac2ce8`。原生无损帧和候选 MP4 分别在本轮服务器运行根中的 `native/RGB-color-film/frames/` 和 `verified/media/native_clean.mp4`。 [解码与文件身份](evidence/surface/film_media_readback.json)
