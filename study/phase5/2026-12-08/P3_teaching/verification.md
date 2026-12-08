# Phase V 教学包技术核验

2026-12-08 在 Phase V 研究工作树从仓库根目录验证，源码基线 `4466a02`。输入是随仓库保存的 Phase II–V 指标、回执和配置。本轮教学新增输出皆位于 [课程目录](curriculum.md) 下。探针只读输入并写 JSON 到标准输出。

| 检查 | 实际执行 |
| --- | --- |
| 课程结构 | 10 个模块每个 12 项，30 道验收题，评分台包含 7 门必修和 3 个待答实践，170 个本地路径及锚点核对通过 |
| 标准库入口 | Python 3.10，七个子命令共 19 次回放，执行不同时间窗、A/B 相机、W1/W2/W3、两种深度门限、早晚点投影、两个随机种子及巡航控制 |
| A 像素复算 | 世界点与历史 Float32 读回相差小于 \(10^{-7}\) SfM 工作单位，体素格、默认邻居门和历史回执一致；收紧阈值有拒绝变化 |
| B 小栅格复算 | 默认候选、点中心对照、occupied/unknown、闭环、注入挡块及自定义替代闭环均执行；此部分使用教学栅格 |
| C 实际评价复算 | 两种子每臂 31 个固定相机、3,444,086 个官方激光参考像素；逐帧平均与汇总回执对照 |
| 项目数值核心 | 现有环境 NumPy 1.26.4 / SciPy 1.15.3 下 20/20 CPU 单测通过 |
| 项目实际调度入口 | `recon.gaussian.schedule.schedule` 对 154 图运行 2,000 和 15,000 步调度配置，输出用于 M06 检查 |

系统 Python 缺少 NumPy，首次执行项目核心单测在导入阶段停止。使用已有 `../fly2twin_work/environment/native/bin/python` 重跑成功。教学探针继续使用系统 Python 标准库。

```bash
python3 -B study/phase5/2026-12-08/P3_teaching/hands_on/probe.py --help
../fly2twin_work/environment/native/bin/python -B -m unittest discover -s recon_core/tests -v
```

用户答题、提交实操和个人掌握仍待本人记录。 [评分台](learning_dashboard.md)
