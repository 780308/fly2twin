# 复现

从仓库根目录运行下列命令，传入不存在的新目录。它复跑九楼时钟/手眼基线、两场景 CPU VGGT，读取室外1原始消息，启动隔离日志目录的 FAST-LIO 进程，随后重建尺度对照与地图。依赖服务器已有 ROS1、原版 VGGT 权重、Phase II 环境和 rosbags 环境。

```bash
bash scripts/phase9/sensors/reproduce.sh ../fly2twin_work/phase9_sensor_reproduction_new
```

正式目录为 `../fly2twin_work/phase9_20261211/`，本轮第二次完整运行保存在其 `sensor_reproduction_001/` 子目录。重跑对照所有数值表，进程启动时间和 ROS 的 bag 写入时间可变化。历史原始记录与 FAST-LIO 编译路径挂成只读，日志另存。首次地图命令因缺少 scikit-image 在导入时退出；正式运行使用 Phase II 已验证的体素包络导出器。

查看 `outdoor_map_002/traversability_map.npz` 时分别读 `state`、`floor_evidence` 和 `center_candidate`，0/1/2 表示未知/自由/占据。`plane_height` 只在实测支撑格有值。另可在点云/网格查看器打开 `collision_mesh.ply`，单位米，Z-up，坐标原点是本地 FAST-LIO 求解参考。它与原始 S80 的显示坐标不同。
