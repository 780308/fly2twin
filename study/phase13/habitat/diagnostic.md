# Freiburg3 事后核查 · Habitat-GS 低障碍分歧

**s4-13 的首处分歧在 Recast 高度场。** USD 见证面 82615 完整进入建网。它覆盖的四格在栅格合并及低障碍过滤后均有可走顶面，之后四格都通过半径侵蚀。Detour 在同一多边形内返回直线，而共用 USD 检查发现半径 134 mm 圆柱包络与原始低障碍面相交。[有向车体扫掠](../physical/oriented.md)显示原朝向直行仍有至少 49.498 mm 间距。

**s4-04 的见证格也曾被标成可走，随后全部被半径侵蚀删除。** 侵蚀基于可走跨度的连通边界，附近地面仍离原始障碍面不足 0.134 m。后续轮廓和路径又向原面靠近少许。即使不加端点桥接，原始 D 折线也会受阻。

## 输入与同源证明

重新打开 `fr3/run_001/A/scene/scene.usda`，核对签收的 `physical/admission_001/pass_01/fr3/dev/admission/admission.json` 及原 D 运行。由实际 USD 合成体重导的 84,606 顶点、124,552 三角形文本与冻结建网输入逐字节一致。D 先写 26,466 张支撑面，故障碍局部索引 82615 对应建网面 109081，84379 对应 110845。在 `(x,y,z) → (x,z,−y)` 后逐顶点相等。该变换保持米制、行列式为 +1。两张面都在车身高度检查范围内。

探针将自写 GNU 链接钩子加到原 PathFinder 对象和原版 Recast/Detour 静态库，原函数和输入参数不变。追踪版 NavMesh SHA-256 为 `b446e9a53c98d8e76e266323a0c0dfc10f6a3e36d3b3e33ce852ceee429ece70`，44 条官方查询 JSON SHA-256 为 `c4e7fd9d8b09544a9d12f7da29256505ee3dd230ec2cc4a8048874c331ed4d2b`，均与冻结文件逐字节一致。最终建网、查询与 USD 重开的 PID 分别为 2012874、2012876、2012878，退出均为 0。首次链接因静态库顺序失败，移前探针对象后通过，初次日志保留。

| 证据 | s4-13 | s4-04 |
| --- | --- | --- |
| 见证面顶点高度及坡度 | 12.50–29.84 mm，37.26° | 19.04–28.46 mm，23.72° |
| 原段距见证面的 XY 最近距离、该面点高度 | 87.887 mm、15.971 mm | 70.711 mm、20.926 mm |
| D 原始折线距该面，未加桥接 | 87.887 mm | 76.949 mm |
| 水平吸附 | 两端均小于 0.10 μm | 起点 6.252 mm，目标约 0.05 μm |
| 成品 Detour 走廊 | 多边形 11，返回两点，直行检查达目标 | 12 → 13 → 11，返回两点，直行检查未达目标 |
| 见证面所覆盖的格在侵蚀后 | 4/4 可走，region 5 | 0/4 可走，region 0 |

## 分歧位置

两张面都陡于 15°，每张单独栅格时四格均为不可走 area 0。建网用 20 mm 水平格、10 mm 竖格。Recast 在单格剪裁后向下取高度下界、向上取上界，最低一层占至少一格。USD 在该区域使用支撑平面 Z=0，Recast 的地板跨度为 `[0,1]:63`，离散跨度顶在 10 mm。两张面在见证格的离散顶都在第 3 格，即 30 mm。跨度顶差 `3−1=2` 恰好等于 2 格台阶上限。2 cm 约束比较离散跨度顶，不能按现场三角形最高点直接推断可走标记。 [Habitat 配置及调用顺序](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/src/esp/nav/PathFinder.cpp#L779-L885) [Recast 高度取整与合并](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/Recast/Source/RecastRasterization.cpp) [低障碍过滤](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/Recast/Source/RecastFilter.cpp#L23-L62)

- **s4-13。** 面 109081 在 `(417,148)`、`(417,149)` 的 `[1,3]:0` 和地板合并成 `[0,3]:63`。`(418,149)` 先写入分离的跨度，后续相邻面 109089 又合并成 `[0,3]:63`。`(418,148)` 在栅格结束时仍为 `[0,1]:63 | [2,3]:0`。低障碍过滤因顶差正好 2，将上层改成 area 63，净空过滤随后剔除净空仅 1 格的下层。四格在紧凑场都有第 3 格的可走顶面及四向邻接，侵蚀完均保留。见证面投影已经与保留格和 Detour 多边形 11 相交，短段全长在侵蚀后的低层格投影内。差异出现于轮廓简化和高度细化之前。
- **s4-04。** 面 110845 在 `(375,166)` 已合并为 `[0,3]:63`，另三格的 `[2,3]` 由低障碍过滤改为可走。全部通过净空并进入紧凑场，侵蚀后全部删除。见证面到保留低层格投影仅 82.223 mm，到成品 Detour 走廊为 75.631 mm。官方折线的 19.665 mm 位于保留格投影外。成品多边形构建增加了一部分差异，但 82.223 mm 在该步骤前已小于车身半径。返回路线的两个端点没有中间折点，起点轻微吸附也未解除与该面的冲突。 [Recast 半径侵蚀](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/Recast/Source/RecastArea.cpp#L36-L215) [Recast 轮廓简化](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/Recast/Source/RecastContour.cpp)

实录配置为可走高度 20 竖格、台阶 2 竖格、侵蚀 7 水平格。探针只记录到一次侵蚀，Detour 的半径字段存于网格头。原始三角面未经膨胀。轮廓简化上限 1.3 个水平格，高度细化采样间隔 120 mm、标称最大高差 10 mm。s4-13 的竖向吸附约 10.0/12.3 mm，说明详细表面高度与直线路径返回顶点的 Z=0 有别。它本身解释不了在详细网格生成前已经发生的低障碍可走化。以上因果链针对载入的重建碰撞面。Freiburg3 没有独立几何真值或这两条路径的轮驱通过证据。 [Detour 网格头](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/Detour/Source/DetourNavMeshBuilder.cpp#L475-L483)

## 回读与复跑

[诊断 JSON](diagnostic.json) 含原始顶点、逐格跨度、路径、最短距离及校验值。服务器诊断根为 `/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/habitat/diagnostic_001`。先读 `final/trace_full/target_face_raster.csv` 和 `target_cell_merges.csv`，再顺序读 `01_raster.csv` 至 `07_regions.csv`、轮廓和 Detour 走廊表。局部按原输入面顺序重放的所有见证格与整场高度场一致。日志和原始命令在 `jobs.jsonl`。

从 Phase 13 仓库根目录复查时，新建输出目录。

```bash
ROOT=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
HAB="$ROOT/habitat/run_001"
D="$(mktemp -d "$ROOT/habitat/diagnostic_001/recheck_XXXXXX")"
mkdir "$D/trace_full"
python3 scripts/phase13/habitat/diagnostic/relink.py "$HAB/cpu-build" "$D"
PHASE13_RECAST_TRACE="$D/trace_full" "$D/nav_inspect" build \
  "$HAB/fr3_dev/triangles_y_up.txt" "$D/fr3_full_trace.navmesh"
PHASE13_RECAST_TRACE="$D/trace_full" "$D/nav_inspect" query \
  "$D/fr3_full_trace.navmesh" "$HAB/fr3_dev/habitat_queries.json" "$D/fr3_full_trace_paths.json"
NATIVE=/home/dongxianghong/projects/fly2twin_work/environment/native/bin/python
USD=/home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/physical/run_001/site:$USD" \
  "$NATIVE" -m scripts.phase13.habitat.diagnostic.inspect "$ROOT" "$D"
```
