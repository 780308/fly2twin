# 九楼 CPU 复跑

从 Fly2Twin 根目录执行。已有 CAL_DEV 高低窗和 Phase IX 固定 B FAST-LIO／IMU 重跑记录以只读方式使用。投影复用服务器 input_prepare_v2 归档内的 polynomial_camera.py。每窗回执记录实际原始袋、位姿、源码 SHA-256 和环境。 [高窗回执](receipts/high_capture.json) · [低窗回执](receipts/low_capture.json) · [评分回执](receipts/score.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
floor9_run=../fly2twin_work/phase9_completion_20261211/floor9_reproduce_001
floor9_code=scripts/phase9/metric_supplement
floor9_python=../s20_work/floor9_minimal_scene_pilot/environment/bin/python
mkdir "$floor9_run"
git status --short > "$floor9_run/workspace_status.txt"
for window in high low; do
    /usr/bin/time -v -o "$floor9_run/${window}_capture.time" "$floor9_python" -Bu \
        "$floor9_code/floor9_capture.py" "$window" "$floor9_run/$window" \
        > "$floor9_run/${window}_capture.log" 2>&1 || exit
done
/usr/bin/time -v -o "$floor9_run/score.time" "$floor9_python" -Bu \
    "$floor9_code/floor9_compare.py" "$floor9_run" "$floor9_run/score"
/usr/bin/time -v -o "$floor9_run/diagnostics.time" "$floor9_python" -Bu \
    "$floor9_code/floor9_diagnostics.py" "$floor9_run" "$floor9_run/review"
../fly2twin_work/environment/native/bin/node "$floor9_code/floor9_browser.cjs" \
    "$floor9_run/review/index.html" "$floor9_run/review/browser_receipt.json" \
    ../fly2twin_work/progress/.browser
```

正式 floor9_003 的两窗采集并行，各用 10.84/11.39 s，评分 17.98 s，展示 6.64 s，单进程最大 RSS 约 879 MiB。两次实际运行约 692 MiB 新产物，GPU 0 小时。首次浏览器命令用系统 Node 12，无法加载 node:assert/strict，切换已有 Native Node 后成功。正式运行与独立目录 floor9_002 的 11 项关键文件 SHA-256 一致，包括逐像素误差、拟合输入与结果、和原始回波逐点去畸变记录。正式窗的源码基线提交 e54cec6709fd2bfee943b0d38cca2d5447470768。新增脚本与依赖以执行时哈希确认。 [数值复跑回执](receipts/replay.json) · [服务器整包校验清单](receipts/server_artifacts.sha256)

```bash
floor9_hashes="$PWD/study/phase9/2026-12-11/supplement/floor9/receipts/server_artifacts.sha256"
(cd ../fly2twin_work/phase9_completion_20261211 && sha256sum -c "$floor9_hashes")
```
