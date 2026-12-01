# 可重读快照

- [选定九边的阶段数值](edge_snapshots.json) 包含逐边姿态、相机中心与有效状态。[旋转优化前缀](three_rotations.csv) 单列三条原异常。[1143 边姿态、去留和旋转残差](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/baseline_analysis_01/rotation_graph.json)
- [原生基线二进制快照](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/baseline_retry_02/models) 的 `tracks_prerun` 为 Track 建立前缀，`progress_00` 全局定位后，`progress_01` 至 `03` 为各 BA 回调，`progress_04` 为重三角化、BA、最终过滤后，`export` 是映射器实际返回结果。 [运行日志](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/baseline_retry_02.log)
- [单变量干预原生快照](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/match_count_01/models) 阶段编号与基线相同。 [逐匹配结果](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/match_count_analysis_01/keypoint_trace.csv)
- [旋转前缀全部配对](/home/dongxianghong/projects/fly2twin_work/phase2_20261201/m2_trace_01/rotation_prefix_03/all_graph_rotations.csv) 的列给出三种求解截点到单边解与 D 的角距离。`null` 相机中心对应 Global positioning 之前尚无有定义的位移。
