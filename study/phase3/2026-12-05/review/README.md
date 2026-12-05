# 独立复核回执与复跑

复算结果见 [独立复核](../independent_review.md)。从 Phase III 工作树根目录运行以下命令。需能读取同级 `fly2twin_work`。脚本以只读方式访问冻结源，在工作目录新建临时数据库副本供 PyCOLMAP 读取。

```bash
phase3_data=$(realpath ../fly2twin_work/phase3_20261205)
phase3_native=../fly2twin_work/environment/native/bin/python
phase3_ros=../s20_work/floor9_minimal_scene_pilot/environment/bin/python
phase3_review=study/phase3/2026-12-05/review
phase3_scratch="$phase3_data/review_independent_01"
mkdir -p "$phase3_scratch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"$phase3_ros" -B "$phase3_review/readback_p1.py" "$phase3_data/p1_s20_02" \
  > "$phase3_scratch/p1_readback.json"
"$phase3_native" -B "$phase3_review/sample_p1_projection.py" "$phase3_data/p1_s20_02" "$phase3_scratch" \
  > "$phase3_scratch/p1_projection_samples.csv"
"$phase3_native" -B "$phase3_review/readback_windsor.py" "$phase3_data/p2_windsor_01" \
  > "$phase3_scratch/p2_readback.json"
"$phase3_native" -B "$phase3_review/readback_p3.py" "$phase3_data/p3_pruned_retry_01" \
  --control "$phase3_data/p3_replay_control_01" --scratch "$phase3_scratch" \
  > "$phase3_scratch/p3_readback_final.json"
"$phase3_native" -B "$phase3_review/readback_m5.py" "$phase3_data/p4_m5_high_budget_01" \
  ../fly2twin_work/phase2_20261201/m5_mesh_convergence_01 \
  --compare-summary "$phase3_data/p4_m5_high_budget_01/summary" \
  > "$phase3_scratch/p4_readback.json"
```

P1 [原始时戳与分母](receipts/p1_readback.json) · [六张投影复算](receipts/p1_projection_samples.csv)

P2 [PTS、JPEG 和稀疏模型重开](receipts/p2_readback.json)

P3 [环路、干预数据库、模型及固定深度分母](receipts/p3_readback_final.json)

P4 [逐臂分子、分母和配对区间复算](receipts/p4_readback.json)
