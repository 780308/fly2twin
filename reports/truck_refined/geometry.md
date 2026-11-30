# Truck 的激光几何评价与静态表面

每个参与评分的场景先用 220 对训练相机中心估计工作坐标到激光坐标的 Sim(3)。对应关系由源照片与官方照片逐图匹配，并核对官方参考相机轨迹。其余 31 个相机用于检验该变换。在官方 Truck 裁剪体内进行三次相似 ICP，使用 2.5 mm 体素，再以 5 mm 为阈值统计双向最近邻。下表给出百分数；重建→激光得到 precision，激光→重建得到 recall，F-score 为两者的调和平均。激光真值原有 8,071,886 点，裁剪和降采样后每组均评估 6,251,918 点。[官方评价说明](https://www.tanksandtemples.org/tutorial/) · [本轮评价实现](../../scripts/truck/geometry_score.py)

| DA3 组别与几何 | 裁剪后重建点数 | Precision | Recall | F-score |
|---|---:|---:|---:|---:|
| A 融合点云 | 136,114 | 8.54% | 1.17% | 2.06% |
| B 融合点云 | 全局配准未通过 | — | — | — |
| D 融合点云 | 131,046 | 8.47% | 1.12% | 1.98% |
| C-stills 融合点云 | 125,410 | 7.97% | 1.01% | 1.79% |
| A 的静态碰撞表面，固定 A 点云配准 | 865,229 | 15.00% | 9.05% | 11.29% |

B 中一部分轨迹与参考坐标一致，另外几段翻转。其 220 个训练相机中的 163 个落入 0.2 m 配准门限，31 个开发相机的中心残差 P90 达到 7.86 m。继续给整份 B 场景报单一全局几何分数会掩盖这些分段。D 恢复到全部 220 个内点，开发相机中心残差 P90 为 5.53 mm。A 的对应值为 4.68 mm。这些是相机一致性数据，表面几何另按上表计算。[B 配准记录](../../../fly2twin_work/truck/B/laser/da3/trajectory.json) · [D 配准记录](../../../fly2twin_work/truck/D/laser/da3/trajectory.json)

A 的源几何独立估得每工作单位约 1.82 m；实际融合体素 0.02 工作单位在此次对齐下相当于约 3.64 cm。即使轨迹位置能对齐到几毫米，融合密度与深度预测误差也会限制 5 mm 阈值下的覆盖。A 重建点到激光的中位距离为 3.28 cm，反向为 1.80 cm。检查误差图时，留意命中率低的薄边和遮挡面；水平切片的蓝、橙点分别来自激光和重建，浅色表示投影落在同一格。[准确度图](../../../fly2twin_work/truck/A/laser/da3/precision.jpg) · [完整度图](../../../fly2twin_work/truck/A/laser/da3/recall.jpg) · [激光坐标切片](../../../fly2twin_work/truck/A/laser/da3/section.jpg)

静态表面只使用训练深度。A·DA3 的碰撞 OBJ 重开后有 120,000 面、45 个连通分量、7,698 条边界边，非有限顶点、退化面和非流形边均为零。对 OBJ 发射 170,128 条开发相机射线，其中 116,252 条命中（68.33%）；中央矩形命中 91.24%，图像最上方四分之一区域命中 17.45%。这些分区按像素位置划分。用固定点云配准评价该网格时先均匀采样 2,000,000 点，seed 42，采样均匀度和表面补插影响结果。该分数应和同一表面协议的模型比较。[拓扑与分区分母](../../../fly2twin_work/truck/runs/A-da3-15000/surface/asset.json) · [射线视图](../../../fly2twin_work/truck/runs/A-da3-15000/surface/raycast.jpg) · [静态表面激光评价](../../../fly2twin_work/truck/A/laser/da3-mesh/summary.json)

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
PGPY="$FLY2TWIN_WORK/../s20_work/method_baselines/environments/pgsr_r0/bin/python"
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2 "$PGPY" -m scripts.truck.geometry_score \
  "$FLY2TWIN_WORK/data/prepared/A" "$TRUCK_WORK/A/fuse/da3" \
  "$FLY2TWIN_WORK/data/sources/truck_tnt_gt" "$FLY2TWIN_WORK/data/prepared/A/official_reference_evidence.json" \
  "$TRUCK_WORK/A/laser/da3"
```
