# P3 实验入口

在 Phase III 工作树根目录运行。等待 S20 与 Windsor 释放单机执行顺序后启动。

```bash
bash study/phase3/2026-12-05/GLOMAP_cycle/run_cycle.sh p3_reproduce_01
```

新目录 `../fly2twin_work/phase3_20261205/p3_reproduce_01/` 保存每阶段起止时间、退出码、独立标准输出和标准错误、代码与输入 SHA、模型和产物 SHA。锁定的连续权重与剔除列表都在诊断阶段写入 `diagnosis/interventions_locked.json`。完整短环、路径和竞争边表置于工作目录。生产判断与实际运行身份见实验结论。[实验结论](conclusion.md) · [运行登记](registry.csv)

连续候选明确使用 Python/SciPy 的 Truck 单相机 SO(3) 回放。L1 的观测行和残差直接乘循环权，IRLS 的法方程权重为循环权乘原 Geman–McClure 权重。公开 PyCOLMAP 4.2.0 CPU wheel 提供原匹配数初始化、原始数据库、Track 表示、全局定位、Ceres BA、原生迭代重三角化和导出。Track 连通成员由原有效边及其原匹配重建。回放采用固定首相机的旋转规范、SciPy 稀疏求解器、确定性 Track ID 与排序，另用历史原生 Track 快照检验全一权时的旋转、有效边和 Track 成员复现程度。稳健候选使用同一 wheel 的原生 GlobalPipeline，唯一人工改动是按诊断的盲选结果在数据库副本删除指定图对记录。

合成前置检查同时验证了完整四节点图的 4 个三边环与 3 个四边环、置信权影响真实旋转数值、过滤后固定匹配进入 Track，以及 8 相机 239 点/1,912 次观测通过公开 API 从旋转、Track、定位、BA 到最终可重开导出。正式冻结图实验结果由实际运行回执登记。

同实现全一权控制读取上述目录锁定的输入，在独立目录重新由旋转运行到固定深度评分。

```bash
bash study/phase3/2026-12-05/GLOMAP_cycle/run_replay_control.sh p3_reproduce_01 p3_reproduce_control_01
```

仍有连续导出和已锁定剔除记录时，可单独补跑原生剔除及联合评分。

```bash
bash study/phase3/2026-12-05/GLOMAP_cycle/run_cycle.sh p3_reproduce_prune_01 p3_reproduce_01
```
