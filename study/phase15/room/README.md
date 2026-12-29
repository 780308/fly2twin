# King’s Hall 独立房间准备

2026-12-29 的 `prep_001` 按数据资格锁定 King’s Hall。原世界是 Erik Lernestål 对 Skokloster Castle 一层接待厅的摄影测量扫描，与 ICL Living Room 使用不同的几何、材质和来源。GLB 由 AI Habitat 测试数据集的固定版本 `910c783fb954da8497ea5f811b843a76590ddddc` 提供，SHA-256 为 `b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56`。原扫描为 CC BY 4.0，所用发行包标注 CC BY-NC 4.0，本次按发行包用于非商业研究。数据包与像素保存在服务器。[藏馆说明](https://skoklostersslott.se/en/the-history-of-skokloster-castle/from-monastery-to-castle/the-first-floor/) · [原始扫描](https://sketchfab.com/3d-models/the-king-s-hall-d18155613363445b9b68c0c67196d98d) · [Habitat 归属声明](https://github.com/facebookresearch/habitat-sim#license) · [数据包条款](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes) · [固定资产下载](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes/resolve/910c783fb954da8497ea5f811b843a76590ddddc/skokloster-castle.glb)

| 核查顺序 | 来源与处理 |
| --- | --- |
| 1 | 已签收的 `scene64` 只有高斯外观、期望深度及碰撞/导航表示，缺独立真实表面与同源材质。Habitat-GS 本地 `simple_room.glb` 是 10,828 字节的单元测试房间，只有常色材质，零纹理。已有 ICL 和 TUM 历史结果分别因独立性或缺少匹配要求的独立带纹理模型和可控采集而排除。 |
| 2 | 官方测试包 King’s Hall 有 800,936 个顶点、999,983 个三角面和 8192² 嵌入式无光照材质，数据身份与几何预检通过。 |
| 3 | Van Gogh Room 为官方测试包内的备用合成模型。King’s Hall 已通过资格检查，未使用备用。Replica 候选的卡片称 `apartment_0.glb`，实际发行文件为 `apartment_1.glb`，本轮排除来源标注不一致者。 |

模型按原点与比例 1:1 加载。GLB 坐标实际 Z 向上，与 Habitat 对 `.glb` 的重力约定一致。场地三维外接框约 18.33 × 24.62 × 7.22 m。米制取自发布格式及模拟器的 1.0 换算，扫描现场没有额外尺测。本轮按主地板 `Z=0` 固定光轴水平，冻结站点脚下扫描面相对该平面为 −1.92 至 +3.89 cm。镜头保留 Phase XIV 的 OpenCV `c2w`，640 × 480，整数像素中心，`fx=fy=420`，`cx=319.5`，`cy=239.5`，光心前偏 0.055 m，低、高光心 0.18/1.40 m。参考深度为源三角面的单射线首个正光轴 z，未命中为零。构建及先采 PNG 仅储存 0.5–6 m，以 5000 单位/m 编码。[GLTF 单位](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#coordinate-system-and-units) · [Habitat GLB 重力](https://github.com/facebookresearch/habitat-sim/blob/main/src/esp/assets/Asset.cpp) · [Habitat 缩放](https://github.com/facebookresearch/habitat-sim/blob/main/src/esp/assets/Asset.h)

## 几何冻结与采集

- 公共场地以 0.10 m 网格检验主地板、上方空间和三角面间隙，沿用 Phase XIV 的底盘保护半径与余量之和 0.2547 m。最大连通域为 173.39 m²，有 16,855 个满足共同条件且具备两组反向朝向的候选栅格。构建保留 181 个基座位置，每处两朝向，共 362 个采集站和 724 个合法高低相机。保护半径用于静态机位准入，本轮准备没有执行物理仿真或实机运动。
- 4 条确认路线均长 1.20 m，方向依次为 0°、90°、180°、270°，每条 10 个低位和 10 个同平移高位检查相机。最小路线中心线间距 7.90 m，保护足迹无重叠。最近构建光心水平距离的最小值、中位数和最大值为 0.345、0.492、0.792 m。全部名单最小光心表面间距为 0.141 m，保护近锥的保守外接球半径为 0.069 m。
- 96 个低位图库均与查询独立布置。0.50 m 且 30° 联合门下，40/40 低位查询各有 1–2 个合格图库，另以 `scipy.spatial.transform.Rotation` 的三维旋转独立复核。候选来自共同几何检查，未使用像素或任务分数确定路线、图库和候选站。距离逐查询记录于几何证据。[geometry.json](geometry.json)
- 公共 72 高位以种子 15072 分层锁定，余下 290 站用种子 15036 和 15090 独立分层得到 M36 和 M90。三组各留一档每站。高位先采实际编码的量程内像素为 13,424,656/22,118,400，`b166_h140` 的量程内计数为零，原帧予以保留。先采 8.35 s、峰值 RSS 约 1.33 GiB，目录 46 MiB。计算使用 Python 3.11.16、NumPy 1.26.4、Open3D 0.19.0、SciPy 1.15.3 与 Pillow 11.2.1，CPU 四线程。
- 额外 8 张校准图使用独立机位。32 个像素以双精度 Möller–Trumbore 复求三角形首交，最大光轴 z 差 1.707 µm。8 张均为 100% 正首交覆盖，RGB 垂直翻纹理坐标负控的平均差为 54.28 灰阶。校准耗时 3.59 s、目录 15 MiB。[获取摘要](receipt.json)

截至准备检查，`prep_001` 只含 `source/`、`lists/`、`calibration/`、`pilot/`。发放门以冻结提交、房间锁摘要和指定清单摘要核对授权。使用无授权的 `scouts.json` 测试 `evaluate --role confirm_low`，实际退出 1，未产生目标或暂存目录。选点只交付 `lists/build.json`、`lists/scouts.json` 和 `pilot/`，图区无需读取源资产、校准、组别或确认路径。[清单摘要](lock.json)

## 服务器入口

在研究工作树执行。已生成的数据可以只读核验。如需在新的 `prep_*` 复现准备，先将固定下载的 GLB 保存到该根的 `source/skokloster-castle.glb`，依次调用 `prepare`、`calibrate`、`scout` 和 `verify`。

```bash
room=../fly2twin_work/phase15_task_real2sim/room/prep_001
roompy=../s20_work/method_baselines/environments/pgsr_r0/bin/python
export PYTHONPATH=../fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=''
"$roompy" -B -m scripts.phase15.room --root "$room" verify
```

`verify` 实测返回 `PASS`，校准为 8 张与 24 个文件，先采为 72 张与 144 个文件。脚本可在后续发放后重查这两批的原始摘要，后续角色不会因此被读取。

确认配置提交后，由独立发放进程使用各阶段独立的许可 JSON。文件写入 `stage`（`construction` 或 `confirmation`）、`freeze_commit`（完整提交 SHA）、`room_lock_sha256`（`lists/lock.json` 摘要）和 `allowed`（将获准组名或角色映射到对应输入清单摘要）。构建 H/M36/M90 的输入清单为 `lists/groups.json`。外部选择组通过 `--groups` 传递同结构的已锁清单。确认角色 `gallery_low`、`confirm_low`、`confirm_high` 及可选合并版 `confirm` 各对应同名相机清单。组目录中只写入自己的 `rgb/`、`depth/`、`manifest.json`。图库和确认角色写入 `rgb/`、浮点 `z/` 和 `manifest.json`。

```bash
"$roompy" -B -m scripts.phase15.room --root "$room" construct --group H \
  --permit "$room/build_release.json" --out "$room/capture/H"
"$roompy" -B -m scripts.phase15.room --root "$room" evaluate --role gallery_low \
  --permit "$room/confirm_release.json" --out "$room/capture/gallery_low"
```

上面两条是锁定后发放接口，准备阶段的已运行结果仅来自 `prepare`、`calibrate`、`scout`、`verify` 和拒绝测试。独立房间定位、重建质量与跨房间归因由后续冻结评测报告。
