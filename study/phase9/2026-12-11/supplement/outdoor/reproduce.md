# Outdoor1 补验复跑

源码以 465a4c96ec4d06d7367a8d78b66d7ed17efdfae0 为恢复时基线，正式与重复回执记录的执行 HEAD 为 e54cec6709fd2bfee943b0d38cca2d5447470768。本轮增加 scripts/phase9/metric_supplement/outdoor 系列入口。使用 Python 3.10.21、NumPy 1.26.4、SciPy 1.15.3、OpenCV 4.11.0 和 rosbags。OpenCV 线程为 2，禁用 CUDA。原始 TAR、索引、SQLite、视觉模型与历史传感器回执均只读。所有记录另存于新运行目录。

从 Fly2Twin 仓库根目录执行，示例新运行编号为 outdoor_cpu_004。正常入口拒绝覆盖已有运行目录。

    export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
    out=../fly2twin_work/phase9_completion_20261211/outdoor_cpu_004
    py=../s20_work/floor9_minimal_scene_pilot/environment/bin/python
    /usr/bin/time -v -o "${out}.time" "$py" -Bu scripts/phase9/metric_supplement/outdoor_complete.py "$out" > "${out}.log" 2>&1
    "$py" -Bu scripts/phase9/metric_supplement/outdoor_sensitivity.py "$out" "$out"
    "$py" -Bu scripts/phase9/metric_supplement/outdoor_visualize.py "$out"
    ../fly2twin_work/environment/native/lib/python3.11/site-packages/nodejs_wheel/bin/node \
      scripts/phase9/metric_supplement/outdoor_browser.cjs "$out" ../fly2twin_work/progress/.browser

正式运行 outdoor_cpu_002 用时 13.78 s，复跑 outdoor_cpu_003 用时 13.01 s。两轮 12 项数值/来源表及 88 份逐点 NPZ 逐字节相同，峰值 RSS 781,832 KiB，GPU 用量为零。首次 outdoor_cpu_001 在汇总保存时遇到 NumPy 整数序列化错误，亦未接入独立历史评分库。修复后使用新 ID 正式运行。首次展示命令因系统 PATH 缺 ffmpeg 退出，使用隔离环境内的 ffmpeg 随后完成 MP4 和浏览验收。[复现场景与 SHA-256](reproduction_receipt.json)

展示包入口为[正式离线 HTML](../../../../../../fly2twin_work/phase9_completion_20261211/outdoor_cpu_002/index.html)。复制 index.html、trajectory_bridge.png、progress.mp4、frames/ 和证据区链接的 CSV/JSON 到同一目录即可离线打开。逐点 NPZ 保留于原运行目录。依次选择桥接 941/953/962，切留出 925/953/1060/1080，更换分段方法并播放视频。
