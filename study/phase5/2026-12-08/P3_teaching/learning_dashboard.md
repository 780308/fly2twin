# Phase V 学习评分台

**本人的回答 0/30，实践通过 0/3，已判通过模块 0/10。当前全部 pending。** 内容交付与个人评价分别登记。每项待本人提交后评分，目前分数字段保留 `pending`。

## 评分规则

| 分数 | 可观察证据 |
| ---: | --- |
| 0 | 本人确认该模块尚未开始 |
| 1 | 能复述主要术语 |
| 2 | 能解释基本原理、变量和单位 |
| 3 | 能用实际项目输入、现场结果和分母解释一个成功例与失败例 |
| 4 | 能独立操作、改变参数或诊断，用可复查的命令及结果解释变化 |

模块 **≥3/4** 计为通过。总计 **≥7/10** 且 01、02、03、04、05、06、10 七门必修均通过，才达到模块验收。三项实践按各自交付要求独立登记 `pending`、`pass` 或 `needs_retry`；判分依据为本人过程、证据可读回及解释正确。 [阶段任务书](../task.md) · [冻结判据](../decision_protocol.md) · [课程](curriculum.md)

## 模块与题目

| 模块 | 必修 | Q1 | Q2 | Q3 | 得分 /4 | 用户回答或证据 | 错误理解 | 补充讲解 | 下次练习 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [01 数据采集](modules/01_capture.md) | 是 | pending | pending | pending | pending | — | — | — | 同一 PTS bin 手算两帧时刻 |
| [02 相机位姿](modules/02_camera.md) | 是 | pending | pending | pending | pending | — | — | — | Windsor A/B 重算轨迹门 |
| [03 深度](modules/03_depth.md) | 是 | pending | pending | pending | pending | — | — | — | 真实像素计算轴向坐标与长度 |
| [04 尺度与回访](modules/04_scale.md) | 是 | pending | pending | pending | pending | — | — | — | Truck 两窗尺度共享边 |
| [05 多视图融合](modules/05_fusion.md) | 是 | pending | pending | pending | pending | — | — | — | 变更深度比阈值并查分母 |
| [06 Gaussian](modules/06_gaussian.md) | 是 | pending | pending | pending | pending | — | — | — | 重算调度与样例颜色 |
| [07 优化](modules/07_optimization.md) | 可选 | pending | pending | pending | pending | — | — | — | 同种子对比不同损失权重 |
| [08 评价](modules/08_metrics.md) | 可选 | pending | pending | pending | pending | — | — | — | 用真实表复算命中和最差视角 |
| [09 碰撞与占据](modules/09_collision.md) | 可选 | pending | pending | pending | pending | — | — | — | 九楼未知体素占比和坐标 |
| [10 仿真巡航](modules/10_patrol.md) | 是 | pending | pending | pending | pending | — | — | — | 足印注入阻断及改路 |

## 三项实践与复述

| 实践 | 实践结果 | 用户回答与运行证据 | 错误理解 | 补充讲解 | 下次练习 |
| --- | --- | --- | --- | --- | --- |
| [A 像素到 Gaussian](hands_on/A_pixel_to_gaussian.md) | pending | — | — | — | 手算固定像素并核对两次阈值 |
| [B 机器人巡航](hands_on/B_patrol.md) | pending | — | — | — | 比较候选再给闭合替代路 |
| [C 指标与用途](hands_on/C_metrics.md) | pending | — | — | — | 两种子重新合计几何命中 |
| [三段复述](teach_back.md) | pending | — | — | — | 每段选择一项实际证据 |

## 提交和登记

可直接在会话按 `M01-Q1`、`M01-Q2`、`M01-Q3` 作答，三项实践用 `A/B/C`，附命令、结果行和解释。课程维护者保存本人原文或可访问记录位置，逐题记录状态、评分依据、错误理解、补讲和一次可核查的重试。教程案例、工具实跑的技术回执和评分均有各自记录。 [题目](quizzes/questions.md) · [三段口述](teach_back.md)
