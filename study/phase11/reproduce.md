# Phase XI 复现与交付

代码基线 `82b6dcb`，协议 `d1cbb2b`，实现 `685be6a`。服务器工作树 `/home/dongxianghong/projects/fly2twin_phase11_20261212`。当前运行 `/home/dongxianghong/projects/fly2twin_work/phase11_tum_pipeline_quality_20261212/run_001`。网页独立发布于 `gh-pages` 提交 `73404db`。解压 `fly2twin_phase11_offline.zip` 后打开 `phase11_delivery/index.html`，在该目录用 `sha256sum -c SHA256SUMS` 核对。`media/RGB-color-native.mp4` 为候选原片，`media/rgb.mp4` 和 `media/gs.mp4` 是已验收原片。三套场景打开 `isaac/{M-RGB,M-GS-new,RGB-color}/scene.usda`，完整高斯见 `model/best_full_gaussians.ply`。运行脚本需检出研究仓库及服务器数据，离线审阅只需浏览器。

## 运行入口

以下为成功运行使用的参数，按阶段串联。全部重建时设置 `FLY2TWIN_WORK` 指向新工作根，将历史数据、模型缓存及 Phase X 只读挂载到原相对位置，保持 `run_001` 在新根中为空。旁侧 `s20_work` 提供既有 Python、ffmpeg 和 ffprobe。原仓库已有的协议和基线用于校验。GPU 任务串行，使用 Isaac Sim 5.0.0 本地镜像。单次捕获命令、镜像 ID、GPU 余量、代码摘要及日志在每个 `native/<arm>/`。

```bash
source scripts/phase11/env.sh
mkdir -p "$run/plan" "$run/native"
cp "$old/film/formal/"{camera_plan,dev_plan}.json "$run/plan/"
"$py" -m scripts.phase11.baseline --work "$work" --run "$run" --ffmpeg "$ff"
"$py" -m scripts.phase11.calibrate "$work"
scripts/phase10/film/run.sh "$run/calibration/package/scene.usda" dev "$run/native/D0" "$run/calibration" D0
"$py" -m scripts.phase11.calibrate "$work" --take "$run/native/D0"
```

按[模型命令](model.md)导出 102 张 H2、R0 来源和两套 M1 图，执行 M2 冻结计划与等步续训。52k 恢复点在 `model/M2_pair/{control,candidate}/restart.pt`。重新 source 环境后执行下列入口。

```bash
source scripts/phase11/env.sh
s=$run/surface
for arm in H2 R0 M-RGB; do
    opts=()
    if [[ $arm != M-RGB ]]; then
        opts=(--gs-root "$run/model/C-res_${arm}_classic/train")
    fi
    "$py" -m scripts.phase11.surface.atlas --work "$work" --output "$s" --arm "$arm" --operation repack
    "$py" -m scripts.phase11.surface.atlas --work "$work" --output "$s" --arm "$arm" --operation C-res "${opts[@]}"
done
"$py" -m scripts.phase11.surface.color --work "$work" --output "$s"
"$py" -m scripts.phase11.surface.source --work "$work" --output "$s"
args=()
for manifest in "$s"/*/C-*/manifest.json; do args+=(--candidate "$manifest"); done
"$py" -m scripts.phase11.surface.diagnose --work "$work" --output "$s/diagnostic_p2" --evidence study/phase11/evidence/surface --film "${args[@]}"
for variant in res color source; do bash scripts/phase11/capture.sh "$variant"; done
"$py" -m scripts.phase11.native "$run" scores color-scores source-scores
scripts/phase10/film/run.sh "$s/M-RGB/C-color/C-color-M-RGB/scene.usda" record-only "$run/native/RGB-color-film" "$run/plan" RGB-color
bash scripts/phase11/check_film.sh
scripts/phase10/film/run.sh "$old/phase10_delivery/isaac/scene.usda" record-only "$run/native/RGB-control-film" "$run/plan" M-RGB
```

C-res 全清尝试在 4455 MiB 空闲条件下切换分辨率时 Vulkan 分配失败，0 帧，进程由协调者停止。日志 `native/RGB-res-film/kit.log`。随后用独立进程直接建立全清目标，实测对象为另一个已过筛选的 C-color 和原照片，保留原相机及可见性控制。仅凭这次切换无法证明 8K 图集能完整录制。[显存错误](evidence/native/oom.txt) · [CPU 失败与恢复](evidence/native/execution_notes.json)

## 发布与复核

本次沿用 GitHub Pages 已有渠道。主片和完整模型对照复用已核验字节，两个新增网页副本各约 1.1 MB。原分辨率片和大资产留在服务器离线包。`publish prepare` 只对新的 Pages 输出目录运行一次。下列验证按 HTTP Range 分段取回，解决长连接整文件读取超时。

```bash
python3 -m scripts.phase11.publish "$work" "$ff" verify
"$work/environment/native/bin/node" scripts/phase11/check_browser.cjs "$work/progress/.browser" https://780308.github.io/fly2twin/showcase/phase11/
python3 -m scripts.phase11.bundle "$work" "$ff" prepare
python3 -m scripts.phase11.bundle "$work" "$ff" finish
```

首次打包误用 `visual_blocks.json`，核实源文件为 CSV 后修正并重跑。离线清单记录包内各文件，仓库清单另含外层 ZIP 的哈希。
