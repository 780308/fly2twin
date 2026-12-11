# Phase IX 导航复现

从 Fly2Twin 项目根运行。为新产物准备独立目录，保持冻结 Phase VIII 数据可读。TUM 程序读取连续深度序列和已冻结动捕变换。King’s Hall GLB、Detour 导航面应来自 Habitat 数据包，在另一台机器上将 asset 对应到两文件的同名路径。源 GLB SHA-256 为 b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56。原扫描与 Habitat 数据包署名见路线报告。[米制地图](full_scene_map_audit.md) · [路径与仿真结果](route_design.md)

~~~bash
work=$(realpath ../fly2twin_work)
phase8="$work/phase8_20261210/package_001"
survey="$work/phase2_20261201/m6_public_rgbd_01/survey"
code=scripts/phase9/navigation
run=$(mktemp -d "$work/phase9_20261211/nav_reproduction_XXXXXXXX")
native="$work/environment/native/bin/python"
python_plot=$(realpath ../s20_work/method_baselines/environments/pgsr_r0/bin/python)
lib_open3d=$(realpath ../s20_work/method_baselines/environments/pgsr_r0/lib/python3.11/site-packages)
usd=$(realpath ../s20_work/floor9_minimal_scene_pilot/environment/bin/python)
asset=/data/yuanhao/scenesmith/external/hm3dsem_v2_open/data/habitat_test_scenes/data/scene_datasets/habitat-test-scenes/skokloster-castle
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2

"$native" -B "$code/tum_map.py" "$survey" "$phase8/costmap.npz" "$code/tum_map.json" "$run/tum_map"
"$python_plot" -B "$code/route.py" "$run/tum_map/conservative_navigation_map.npz" \
  "$phase8/model.json" "$run/tum_route" --observed "$run/tum_map/observed_free_map.npz"
"$usd" -B "$code/package.py" tum "$phase8" "$run/tum_map" "$run/tum_route/route.json" \
  "$run/tum_stage" --tsdf "$survey/registered_rgbd_tsdf.ply"
"$code/run.sh" "$run/tum_stage/tum_patrol.usda" dry "$run/tum_cpu"

PYTHONPATH="$lib_open3d" "$native" -B "$code/castle_map.py" "$asset.glb" "$asset.navmesh" \
  "$code/castle_map.json" "$run/castle_map"
"$python_plot" -B "$code/route.py" "$run/castle_map/conservative_navigation_map.npz" \
  "$phase8/model.json" "$run/castle_route" --targets "$code/castle_targets.json" \
  --observed "$run/castle_map/observed_scan_map.npz"
"$usd" -B "$code/package.py" castle "$phase8" "$run/castle_map" "$run/castle_route/route.json" \
  "$run/castle_stage"
"$code/run.sh" "$run/castle_stage/castle_patrol.usda" dry "$run/castle_dry"
for repeat in 1 2 3; do
  "$code/run.sh" "$run/castle_stage/castle_patrol.usda" formal "$run/castle_cpu_${repeat}"
done
"$native" -B "$code/audit.py" "$run/leg_recheck.json" motion "$run/castle_stage" "$run"/castle_cpu_*

PHASE9_CAPTURE_TIMEOUT_S=12000 "$code/run.sh" "$run/castle_stage/castle_patrol.usda" record "$run/castle_record"
ffmpeg=$(realpath ../s20_work/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2)
ffprobe=$(realpath ../s20_work/calibration_environment/li_init_ros1/bin/ffprobe)
"$native" -B "$code/media.py" "$run/castle_record" "$run/castle_stage/costmap.npz" "$run/castle_media" \
  --repeat "$run/castle_cpu_1" --ffmpeg "$ffmpeg" --ffprobe "$ffprobe"
~~~

两个物理场景复用 Phase VIII 的机器人模型和 Isaac Sim 5.0.0 容器。CPU 运行在禁用 NVIDIA 设备的容器内。录制前按实际空闲显存检查，在相同 Isaac Sim 原生 Hydra 视口保存逐帧 1920 × 1080，30 FPS。每个画面输出对应一个 120 Hz 的求解器步、实际根和轮子姿态、Hydra 机位矩阵及 PNG 的 SHA。后处理编解码和媒体时间戳验收适用于三个成片。
