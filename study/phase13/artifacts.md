# 服务器产物、取回和校验

**取回时请选 `delivery/handoff_001/*.zip`，本机重开使用内层 `delivery/run_002/*.tar`。** 工作根为 `/home/dongxianghong/projects/fly2twin_work/phase13_real2sim`，下称 `$W`。第一版只保留作包装试验记录，里面的高斯导出欠缺本项目读回所需的相机表和身份文件。Git 保留[完整目录与 SHA-256](evidence/artifacts.json)、[场景摘要](evidence/assets.json)、[离开原目录的 9 份回执](evidence/relocated.json)和轻量证据。下载或转交前请核对[各组件许可和署名](external.md)。

只读报告和交互练习可取[便携阅读包](replay/README.md)，在 `$W/delivery/reading_001` 目录内。全量训练目录和七套模型都无需下载。

## 按用途取包

[取回包完整校验表](evidence/bundles.json)记录 7 个外包 ZIP。用表中同名的 `.zip` 取回，例如 `fr3_A.zip`。每份都有 [NOTICE.md](NOTICE.md)、`SHA256SUMS` 与未经改动的一个内层 tar，A/B 同时附上 [ROBOTIS 许可全文](../phase6/2026-12-08/P0_robot_model/robot_description/LICENSE-TurtleBot3)。保留来源说明和校验表，避免单发模型。使用[外包脚本](../../scripts/phase13/handout.py)时以 `--root "$W" --out "$testdir/bundles"` 写入新目录。7 个 ZIP 的所有成员已逐一回读。另在本机经 rsync 复制 `fr3_A.zip`，校验、提取再完成隔离重开，详见 `ops/handout_001`。去掉封装脚本末尾空行后在 `ops/receipts_003/repeat_zip` 重新生成，七个 ZIP 字节保持一致，随 Git 的回执绑定最终版脚本。没有向外部主机传输。

| 文件，均在 `$W/delivery/run_002/` | 字节 | SHA-256 前 16 位 | 实际重开 |
|---|---:|---|---|
| `fr1_A.tar` | 60,129,280 | `b11f8fc900446e6d` | 照片网格、碰撞、路线、首帧 |
| `fr1_B.tar` | 57,190,400 | `f4e145412390f25e` | 同一物理层，换为高斯源图烘焙 |
| `fr1_H2.tar` | 424,407,040 | `f0ef5a32d075d878` | C 的完整 SH3 与相机，CPU 和 CUDA |
| `fr3_A.tar` | 62,023,680 | `89b3d99bf1eac35f` | 新真实房间的最小交付 |
| `fr3_B.tar` | 57,425,920 | `173df85bc764e70e` | 新房间 B |
| `fr3_H2.tar` | 164,833,280 | `a5f15a41a7f21e2a` | 新房间 C，CPU 和 CUDA |
| `icl_A.tar` | 31,242,240 | `48ec9b24757b55d0` | 合成房间 A，未放入真值 |

7 个未压缩 tar 共 857,251,840 B。A/B 各 18 文件，入口为 `<scene>/<run>/A/scene/scene.usda` 或 B 下同名文件，整棵目录一起保留。`scene.usda` 使用相对路径，同名引用可使入口文本摘要相同，须核对整包。包中 `readback.json`、`first.png` 和 `first_z_m.npy` 是已有训练机位的读回对照。H2 各 7 文件，含 `train/model/{identity.json,export/}` 和 `survey/survey.npz`。要同时获得机载 RGB 和物理交互，请将同一场景的 H2 与 A 配对。H2 不含优化器。

## 在本机验证与重开

以下从研究工作树执行。`delivery` 的核验只读，既查包本身也查原文件。`relocate` 用新的输出目录，在隐藏原始数据、正式运行和第十二阶段旧卷后开包。脚本需要[本机已有运行环境](reproduce.md)。

```bash
cd /home/dongxianghong/projects/fly2twin_phase13_20261223
W=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
python3 -B -m scripts.phase13.delivery --root "$W" \
  --verify study/phase13/evidence/artifacts.json --only fr3_A
testdir=$(mktemp -d "$W/ops/inspect_XXXXXX")
python3 -B -m scripts.phase13.relocate --out "$testdir/read" --only fr3_A
```

单包应显示 `verified 18 files in 1 groups` 和 `fr3_A cpu PASS`。重开图在 `$testdir/read/fr3_A/reopened.png`。第一条去掉 `--only fr3_A` 会核对全部 36 组、6,479 条记录，按相对路径去重为 6,477 个文件。两份 `survey.npz` 分别同时属于 metric 与 H2。用新的 `--out` 去掉第二条的 `--only fr3_A` 并加 `--render-c` 会串行完成本轮 9 个检查，包括两次 GPU 渲染。已有归档挪到别处时可传 `--archives /path/to/tars`。

`ops/package_002` 用时约 15.46 s，含全组回读。`ops/relocate_001` 耗时约 69.78 s。五次网格重开核对 USD、贴图、首帧 PNG 字节和 z（绝对容差 10 μm，另用 NumPy 默认相对容差）。两次 CPU 高斯重开检查字段与相机，两次 CUDA 重画图库首帧，PNG 字节与有效像素数相同。此处单独验证了迁移，不含全套动力学复跑或异机验证。

## 从有权限的工作站取回

在工作站研究分支根目录，`HOST` 为本人已有的 SSH 登录别名。只需复核数字和影片时，直接看分支内的[离线页](replay/README.md)，不必下载模型。以下例子取一个 ZIP，按 Git 里的完整摘要验收后再解包。使用空目录避免多个外包的许可和清单同名。

```bash
set -euo pipefail
W=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
: "${HOST:?请先设置服务器 SSH 别名}"
mkdir take
rsync -avP "$HOST:$W/delivery/handoff_001/fr3_A.zip" take/
python3 - <<'PY'
import hashlib, json, pathlib
p = pathlib.Path("take/fr3_A.zip")
ref = json.load(open("study/phase13/evidence/bundles.json"))["bundles"]["fr3_A"]
h = hashlib.sha256()
with p.open("rb") as f:
    for block in iter(lambda: f.read(1048576), b""):
        h.update(block)
if (h.hexdigest(), p.stat().st_size) != (ref["sha256"], ref["size"]):
    raise SystemExit("包校验失败")
print(h.hexdigest())
PY
(cd take && unzip fr3_A.zip && sha256sum -c SHA256SUMS)
mkdir take/open_fr3 && tar -xf take/fr3_A.tar -C take/open_fr3
```

## 原始目录查找

| 目的 | `$W/` 的下级目录 | 取证入口 |
|---|---|---|
| 初次回归与正式批 | `fr1/run_001`、`fr1/run_002`、`fr3/run_001`、`icl/run_001` | [运行命令与失败](runs.json)、[冷重建](evidence/cold.json) |
| 训练状态、相机和查询 | 两真实房间正式批的 `train/fit`、`poses_*`、`score_*`，三场的 `survey`、`navigation/map`、`queries` | [源图与阶段](engineering.md)、[逐例表](visual/README.md) |
| 影片与轨迹 | `fr1/film_001/fr1_onboard.mp4` 为母片，`fr1/film_share_001` 为轻量版，`fr1/run_002/dry` 和 `dry_B` 为物理证据 | [片钟](media/clock.csv)、[换外观复核](evidence/fr1_drive.json) |
| 外部组件 | `vr/{fr1_001,fr3_001,fr1_sync_001}`、`habitat/{run_001,diagnostic_001}` | [VR](vr/README.md)、[Habitat](habitat/STATUS.md) |
| 准入、分歧和补测 | `physical/{run_001,admission_001,oriented_001,wheel_002,low_views_001,visibility_001}`、`fr3/ray_case_001` | [准入](physical/admission_replay.md)、[有向形状](physical/oriented.md)、[低处](physical/exploration.md) |
| 数据与恢复 | `fr3/input_001`、`icl/{input_001,reference_001}`、`ops/cold_001`、`fr3/recovery_001`、`review/run_001` 至 `run_003` | [原始包清单](runs.json)、[中断演练](evidence/recovery.json) |

fr1 原包在 `/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m6_public_rgbd_01/room_from_validated_ranges.tgz`，SHA-256 为 `5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da`。如只取一组原件，可在 `$W` 下用 `sha256sum -c delivery/run_002/fr1_motion.sha256` 核对本机文件。每个摘要文件都以 `$W` 为相对根。36 组是选定交付物，未覆盖所有扩展、运行日志和缓存。

[返回验收](README.md) · [复跑](reproduce.md) · [成本](cost.md)
