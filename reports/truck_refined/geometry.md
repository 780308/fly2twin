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

## 原版 VGGT-1B 与同一份激光扫描

| 几何输入 | 裁剪及体素化后重建点数 | Precision @ 5 mm | Recall @ 5 mm | F-score @ 5 mm |
|---|---:|---:|---:|---:|
| A 公开相机，融合点云 | 119,793 | 13.76% | 1.61% | 2.88% |
| B 全局求解，融合点云 | 轨迹跨段翻转 | — | — | — |
| D 增量求解，融合点云 | 115,568 | 13.89% | 1.58% | 2.84% |
| C-stills 独立网格，融合点云 | 105,623 | 13.04% | 1.35% | 2.44% |
| A 静态碰撞网格，固定 A 的配准 | 731,574 | 32.35% | 16.64% | 21.98% |
| D/E 交付的静态碰撞网格，固定 D 的配准 | 723,127 | 31.48% | 16.12% | 21.32% |

A 的融合点云到激光的中位距离为 2.14 cm，反向为 1.66 cm。把 A 的碰撞网格均匀采样 200 万点并使用同一个变换后，两向中位距离为 0.99 cm、1.07 cm。5 mm 下仍有大量激光表面没有对应的重建样本。对比不同深度时，使用相同表示和采样方法：A 网格的 F-score 从 DA3 的 11.29% 提升至 VGGT-1B 的 21.98%。[VGGT 点云](../../../fly2twin_work/truck/A/laser/vggt-1b/summary.json) · [精确率图](../../../fly2twin_work/truck/A/laser/vggt-1b-mesh/precision.jpg) · [召回率图](../../../fly2twin_work/truck/A/laser/vggt-1b-mesh/recall.jpg) · [同一切片](../../../fly2twin_work/truck/A/laser/vggt-1b-mesh/section.jpg)

重开 A·VGGT-1B 的 OBJ 得到 119,999 个三角面、56 个连通分量、10,517 条边界边。退化面和非流形边的数量均为 0。31 个开发机位发射 298,220 条射线，有 208,969 条命中（70.07%），中央区域命中 91.52%，图像上部四分之一命中 19.20%。两种深度的射线数随深度网格分辨率变化，各自报告分母。离线包保留原始工作坐标的碰撞 OBJ、带色网格与相机。要叠到此激光扫描的米制坐标，用网格评分 JSON 中的 `work_to_gt_final` 左乘列向量 `[x,y,z,1]`。相机位置做相同变换，方向使用其中的旋转部分。场景的显示竖直来自相机，实际重力方向尚无测量。[拓扑与实际射线](../../../fly2twin_work/truck/runs/A-vggt-15000/surface/asset.json) · [与碰撞网格匹配的配准变换](../../../fly2twin_work/truck/A/laser/vggt-1b-mesh/summary.json) · [B 配准记录](../../../fly2twin_work/truck/B/laser/vggt-1b/trajectory.json)


### E 交付的网格

D/E 碰撞 OBJ 有 66,178 个顶点、119,999 个三角面、66 个连通分量及 13,973 条边界边。复读检查中退化面和非流形边均为 0。实测 209,128/298,220 条开发机位射线命中，中央 68,220/74,555，图像上部四分之一 14,822/76,570。用固定 D 配准测得重建表面到扫描的中位误差 1.00 cm，反向为 1.09 cm。主包包含与该 OBJ 的 SHA-256 一致的米制变换。当前验证覆盖静态表面射线查询，动力学、重力与通行能力另需实测。[网格实验](../../../fly2twin_work/truck/runs/D-vggt-15000/surface/asset.json) · [网格双向误差与配准变换](../../../fly2twin_work/truck/D/laser/vggt-1b-mesh/summary.json) · [激光与表面切片](../../../fly2twin_work/truck/D/laser/vggt-1b-mesh/section.jpg)
