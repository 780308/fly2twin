# 第 3–7 天独立复核

复核从第 2 天提交 `a2220fe` 衔接，读取研究工作树、原生模型及本轮运行目录。第 3–6 天实物通过其各自的控制条件。第 7 天的本机回收和实验来源核查通过，个人教学作答待提交，两台远端仍在认证前超时。复算使用 CPU，直接读取本轮和历史产物，未重复 GPU 训练。 [第 2 天复核](day2_independent_review.md) · [独立复算记录](../../../../fly2twin_work/sprint_20261201/day7_independent/)

## 第 3 天 · 相机与 BA

用 PyCOLMAP 重开两套起始模型和四套优化后的原生二进制模型，逐图比较观测索引、像素、所属 3D 点及内参，独立计算像素误差和 250 条相邻边。全局的 234,584 个观测和增量的 228,853 个观测分别保持不变。放开焦距时主点未变。四组给出可用解，均以 `NO_CONVERGENCE` 结束于 40 次预算。对全局，重投影 P50/P90 从 0.35685/0.99540 px 降至 0.35519/0.98391 px，光轴或完整 SO(3) 超过 60° 或相邻步长超过中位 5 倍的三处异常边仍在。增量保持 0/250。 [复算 JSON](../../../../fly2twin_work/sprint_20261201/day7_independent/ba_check.json) · [BA 原生日志](../../../../fly2twin_work/sprint_20261201/d3_ba_cpu_02/console.log)

从 SQLite 冻结库重新取三条边的已验证内点，用原 keypoint 索引核对最终模型。69→70、109→110、226→227 分别有 627、645、710 对内点。落到同一 3D 点的匹配数，全局为 1/0/0，增量为 455/441/489。用户可打开 109→110 原图，核对共视车斗与后轮，再比较此边全局 170.57° 和增量 9.99° 的完整相对旋转。证据可定位到约束与姿态出现分岔，具体在哪个原生步骤发生仍待记录。报告中的后端比较限定在同一批 132,110 个候选的支持敏感性。两路全量训练 PSNR 和可信外部位姿先验均未在这一对照内验收。 [三处原图](../../../../fly2twin_work/sprint_20261201/E03_same_database_cpu/original_jump_pairs.jpg) · [三边及相邻边明细](../../../../fly2twin_work/sprint_20261201/d3_ba_cpu_02/trace/edge_tracks.csv) · [相同深度支持复算](../../../../fly2twin_work/sprint_20261201/d3_ba_cpu_02/downstream/sensitivity.json)

## 第 4 天 · 深度、窗口和回访

重读 A、D 的四个历史融合缓存，核对各自原生网格 K 与半像素缩放后的 K，重算 392×224 的交集掩码和步长 2 候选。四个缓存各有 220 个训练槽，31/31 开发槽的深度和掩码为零。D 中共同合法像素为 7,427,538，按步长 2 取到 1,850,061 个候选。报表中的支持数为 VGGT-1B 1,732,947、DA3 1,698,017。相机来自 251 图 SfM，固定视角外观评分覆盖从原生深度到融合和训练的整条方法组合。Omega 官方探针为 401/GatedRepo。 [交集复算](../../../../fly2twin_work/sprint_20261201/day7_independent/depth_check.json) · [原生日志和共同网格](../../../../fly2twin_work/sprint_20261201/d4_backend_shared_grid/comparison.json) · [Omega 访问](../../../../fly2twin_work/sprint_20261201/day7_closure_01/omega_access.json)

逐窗核对预测 SHA、帧号和排除的开发图。D40 的 16/12/4 为三窗，共享 4+4 张。16/8/8 为四窗，共享 8+8+8 张。40/30/10 实物只覆盖首个 40 图窗口，同时使用不同网格和卸载设置。用当前登记源码复算合成案例得到与最终 JSON 完全相同的 SHA。带锚的三个已知尺度最大相对误差为 3.905×10⁻⁸。注入 0.04 的双层墙间隙从 0.04489 缩至 0.00150 工作单位，两面距已知真墙仍约 0.03735 和 0.03885。先查看图中两面整体偏移，再解释局部对齐和绝对位置各自需要什么证据。D220 的固定对应残差下降和扫描 F-score 上升支持该轨迹内的收益，D40 开回访的点云 F-score 下降。 [合成复算](../../../../fly2twin_work/sprint_20261201/day7_independent/synthetic_check.json) · [窗口及回访专题](experiments/day4_depth/depth_scale_fusion_study.md)

## 第 5 天 · 融合、训练与导出

九臂均从生产 PLY 重读点数，核对初始 NPZ 指纹、各阶段候选数及五个开发槽为空。九个初始化 NPZ 在初次训练交付和最终融合复跑之间逐字节一致。固定开发覆盖用五张 518×294 像素图。5/10/20 mm 双向点距的两个分母分别为各臂裁剪后预测点数和 893,132 个固定采样激光点。补充可见参考召回单用 780,596 点。以上点距沿用冻结历史 D/VGGT 扫描配准 1.842895 m/工作单位。比较靠近阈值的微小差异时，应保留该配准来源和协议。 [九臂复算](../../../../fly2twin_work/sprint_20261201/day7_independent/fusion_check.json) · [融合专题及覆盖图](experiments/day5_fusion/fusion_screening.md)

对 11 臂重验 170 个输入绑定，共 25 个不同文件。检查共同的归一化、500 个训练采样顺序和固定相机，随后从 `scene.json` 指定的完整 PLY 反序列化全部点和 SH3 参数，对照原检查点。旋转、opacity、SH 逐元素相等，归一化 xyz 最大绝对差低于 1.87×10⁻⁷。全部 45 个导出相机的帧号、K、c2w 和分辨率相同。用 55 对保存的 checkpoint 和 PLY 渲染 PNG 重算差异，最大单通道差为 3 个 8 位等级，最大逐帧平均绝对通道差为 0.000526 等级。GPU 渲染来自生产重开进程，本复核直接重读磁盘模型与对照影像。 [11 臂复算](../../../../fly2twin_work/sprint_20261201/day7_independent/gaussian_check.json) · [基线第 8 帧原图、重开与误差](../../../../fly2twin_work/sprint_20261201/d5_gaussian_01/baseline/evaluation/ply/8-pair.jpg)

Gaussian 几何评分的 553,136 是五个固定机位的有效投影激光像素总数，阈值 5 cm，使用 220 个训练相机锚定的 1.862911 m/工作单位。配对原始逐帧结果表明，基线到关深度臂从 14.792 到 15.275 dB，深度命中从 246,090 到 218,058。固定扫描下外观和深度的取舍可以复查。全场 15k 是历史模型，D40 只支持一个片段、一个随机种子的筛选，本轮未重复做全 220 图训练。 [11 臂受控专题](experiments/day5_gaussian/fusion_3dgs_study.md)

## 第 6 天 · 网格、USD 与射线

读取三份原始网格和五份处理网格的生产独立重载记录。固定面积采样后，网格 F-score 分母是各网格经清理及体素处理的表面样本和固定 6,251,918 个激光点。固定查询分母是 31 机位的 298,220 条射线，60k 网格命中 209,115 条，上四分之一 14,805/76,570。6 万面 USDA 重读获 34,661 个顶点、10,544 条边界边、0 条非流形边。独立施加 Sim(3) 和局部平移后，原始 OBJ 顶点及三角形通过一一对应检查。真实现场重力、地面、未知体积和自由空间仍无验收证据。 [资产分层和网格报告](experiments/day6_asset/simulation_asset_study.md) · [网格列表](../../../../fly2twin_work/sprint_20261201/d6_surface_01/evaluation/comparison.csv)

初版物理通过的 `d6_isaac_03` 把单一颜色写为逐顶点数据，Hydra 报告 1 色对 34,661 顶点。实施方修复索引后，复验 `d6_isaac_04` 的颜色与 payload 逐元素相等，共 34,661 项、21,503 种颜色。视觉与碰撞顶点最大偏差 15.432 μm。对保存的 USDA 直接用独立三角形相交算法查询 20 条射线，命中 12 条、空 8 条，全部与 PhysX 一致，命中距离最大差 0.785 μm。RTX 视口从同一 SHA 的 USD 捕获 800×500 彩色截图，车头和车斗可见表面缺口。生产碰撞使用 CPU PhysX。可将截图的缺口与固定机位射线图并读，再判断静态碰撞可回答的问题。 [独立几何和射线](../../../../fly2twin_work/sprint_20261201/day7_independent/asset_check_final.json) · [最终 USD](../../../../fly2twin_work/sprint_20261201/d6_isaac_04/truck_collision.usda) · [RTX 视口截图](../../../../fly2twin_work/sprint_20261201/d6_isaac_screenshot_05/isaac_viewport.png)

## 第 7 天 · 复跑记录、研究问题和用户验收

47 条登记、263 个不同来源文件重新散列，复算证据表与交付表相同。历史条目按各自保存的运行身份核验，只有后补源码定位的条目在来源栏明示。主控干净检出 CPU 测试回收 2/2 件，本地 GPU 调度与模型实验有独立记录。两台远端、跨主机回收和远端 Isaac 未完成验收，主控保持本机串行方案。 [实验登记](experiments/experiment_registry.csv) · [证据表](experiments/day7_audit/registry_audit.csv) · [本机回执](../../../../fly2twin_work/sprint_20261201/day7_closure_01/scheduler_clean_receipt.json) · [远端复测](../../../../fly2twin_work/sprint_20261201/day7_closure_01/ssh_recheck.json)

文献核对保留了两条工程观察。GLOMAP 原文明确区分两视图几何、全局姿态、建轨和 BA。Truck 的证据还需追到第一个异常阶段。Tanks and Temples 的原评价公式明确以各自样本作为精确率和召回分母，可解释同一网格的采样分布为何影响数值。这两条观察均待额外场景或重复验证。 [GLOMAP 原文](https://arxiv.org/html/2407.20219v2) · [Tanks and Temples 公式](https://tanksandtemples.org/tutorial/#appendix-b-compute-f-score) · [本周文献与后续判别](observations/literature_notes.md)

### 用户可以亲手核对

1. 在 [教学页](http://127.0.0.1:8771/) 切换训练/开发帧、点云和高斯，再在进度视频中跳播。页面使用第 2 天的微型端到端成品，第 5 天的短训可单独打开第 8 帧误差图查背景空洞。
2. 打开 [最终 USD](../../../../fly2twin_work/sprint_20261201/d6_isaac_04/truck_collision.usda) 并查看 `/World/Truck/Visual` 和 `/World/Truck/Collider`。确认 stage 的 Z-up 和每单位 1 米，按 [射线记录](../../../../fly2twin_work/sprint_20261201/d6_isaac_04/isaac_probe.json) 查看 8 帧中前三条命中与随后两条未命中。
3. 从研究工作树根目录复算关键实物。教学验收另需本人提交一张流程图及三个模块复述。 [题目与评分标准](teach_back.md)

```bash
source scripts/truck/env.sh
independent="../fly2twin_work/sprint_20261201/day7_independent"
for check in ba depth fusion; do
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python "$independent/model_check.py" "$check"
done
for check in gaussian asset; do
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python "$independent/asset_check.py" "$check"
done
```
