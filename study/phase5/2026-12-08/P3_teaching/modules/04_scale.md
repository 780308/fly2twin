# 04 窗口尺度、共享帧、Revisit 与 Sim(3)

## 直觉

分窗口推理像分段用不同刻度的尺测场景。共同拍到的画面能传递尺之间的比例，参考轨迹能固定整个连通分量的一把尺。后来回到同一地点时，可用不同时间观测的几何重叠检查漂移。

## 公式

\[
X^{\mathrm{ref}}=s R X^{\mathrm{local}}+t,\quad
r_{ab}=\mathrm{median}_{i\in a\cap b}\mathrm{median}_{p\in M_i}\ d_{a,i,p}/d_{b,i,p},
\quad (\ell_b-\ell_a)\approx \log r_{ab},\quad \ell_a=\log s_a.
\]
回访的局部几何项可比较 \(r_{ij}=n_j^\top(X_i-X_j)\)，需检查对应是否通过距离与法向门。

## 变量

\(s>0,R\in SO(3),t\) 是 Sim(3) 的尺度、旋转、平移；\(M_i\) 是共享帧双侧有效像素；\(r_{ab}\) 是深度尺度边的测量，\(\ell\) 是对数尺度；\(X_i,X_j\) 是跨时段世界点，\(n_j\) 是对应面的法向。参考轨迹如果使用 SfM 单位，拟合结果延续该单位。

## 源码

[scale.py](../../../../../recon_core/scale.py#L44) 的 `trajectory_prior`、`shared_depth_ratio`、`solve_window_scales` 形成轨迹和相邻窗约束。[revisit.py](../../../../../recon_core/revisit.py#L88) 的 `frame_log_scale_corrections` 是另一层逐帧回访修正。

## 真实输入

Truck Phase II 的 220 张训练图在 W1 中组成 18 窗，K000→K001 共用源帧 14、15、17、18。每条边回执还包含实际可用共享帧数。 [逐窗成员](../../../../phase2/2026-12-01/M3_depth_scale/windows.csv) · [共享边](../../../../phase2/2026-12-01/M3_depth_scale/shared_edges.csv)

## 真实输出

每窗尺度、是否得到锚定以及边的 log 残差。启用回访时再记录逐帧修正和固定匹配的残差。 [回访轮次](../../../../phase2/2026-12-01/M3_depth_scale/revisit_rounds.csv) · [逐帧修正](../../../../phase2/2026-12-01/M3_depth_scale/frame_corrections.csv)

## 成功案例

W1 的共享边绝对 log 残差中位数由 0.1038 降为 0.0785，18/18 窗有约束。W3 回访第一轮的 169,277 个固定对应点到面中位残差从 0.01027 降为 0.00922 工作单位。 [窗口与回访报告](../../../../phase2/2026-12-01/M3_depth_scale/M3_window_scale_revisit.md)

## 失败案例

W1 在共享项下相邻尺度残差降低，5 mm F-score 却由 0.986% 降为 0.710%。W3 的共享臂覆盖为 57.45%，双向点距 P90 为 304.0/69.2 mm，相对同排程轨迹臂几何更差。 [激光与覆盖对照](../../../../phase2/2026-12-01/M3_depth_scale/geometry.csv)

## 动手

运行窗口探针。计算该边 \(\ell_b-\ell_a-\log r_{ab}\) 并与表中的绝对残差口径核对。把两个尺度同时乘 2；给出边残差、单帧绝对深度和参考轨迹拟合各自变动。随后换 W2 重新跑一遍。

```bash
python3 study/phase5/2026-12-08/P3_teaching/hands_on/probe.py windows --schedule W1 --first K000 --second K001
```

## 常见误解

共享边控制相对尺度；无锚分量全体加上同一个 log 偏移仍满足差值约束。回访残差受对应和可见性影响，绝对几何指标仍需独立参考。

## 验收题

完成 [04 尺度与回访](../quizzes/questions.md#04-尺度与回访) 的三道题。

## 上下游

M02 提供参考轨迹，M03 提供窗口深度，M05 接收同一参考尺度的深度来重投影和融合。
