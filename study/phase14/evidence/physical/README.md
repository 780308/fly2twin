# E3 独立物理资产对照

H 和 M90 分别把 362 帧光轴深度投进严格观测栅格，再用同组原生分辨率深度检查空闲列。原地图为 5 cm 格，重复证据门是 3 帧，深度范围为 0.5–6 m。各组的支撑地面只覆盖重复观测格，独立障碍网格从各自的 TSDF 提取。构建时核验所选 RGB-D 的逐文件摘要、K、c2w 和父 TSDF 回执。每组从独立进程重开组成 USD，校验实际载入层、三角面和世界变换。旧地图只用于生成自然路径和诊断候选。

两层各自评估 `PASS`、`BLOCKED`、`UNKNOWN`。联合决定要求两层都允许才通过，任一层判断受阻即受阻，其余拒判。主安全口径包含 0.120710678 m 余量，同时保留 0.134 m 的裸半径结果。独立参考用校准后的发布版 OBJ 逐路径检查。固定 .4 m 路径的几何判定与共同物理支架上的动力学短程实走分别登记。

误放除以参考受阻数量，误封除以参考通过数量。拒判按全样本、参考通过及参考受阻分别计数。已知可通行但未获许可包含误封和拒判。自然样本、专门选取的诊断样本和旧 64 条公开回归各有自己的分母。圆柱余量检查的结果用于本室内合成场景的路径比较。

## 工程小样

`physical_probe_001` 内以 Phase XIII ICL 的 362 帧构建输入核对工程接口。独立参考使用另造的平地与直墙解析夹具。四条夹具路径覆盖两类参考判定。配对汇总用人为指定的三态模拟输出核对公式和 CSV 独立复算。

| 阶段 | 壁钟 | 峰值 RSS | 服务器运行目录 |
|---|---:|---:|---|
| 362 帧建图与碰撞导出 | 6.24 s | 483856 KiB | `physical_probe_001/build_001` |
| 独立进程重开 USD 并检查两路径 | 0.41 s | 162696 KiB | `physical_probe_001/predict_001` |
| 独立 OBJ 夹具校准和四路径标签 | 0.84 s | 342896 KiB | `physical_probe_001/reference_analytic_001` |
| 配对汇总 | 0.11 s | 见 `resources.txt` | `physical_probe_001/score_analytic_001` |

各隔离工作进程保留 `launch.json`、`audit.json`、`worker.log`、`resources.txt` 与 `result/`。执行 CPU Python、Numba 和 USD 的来源在工作进程清单中列明。工作进程使用独立网络、进程和挂载命名空间，输出目录为宿主机唯一可写挂载项。

[正式路径冻结摘要](frozen_paths.json)登记三份文件摘要。新开发和确认自然样本为 9 和 13 条，候选空间不足以在中点间距门内达到每组 24 条目标。跨区中心线最近距离 0.585235 m，裸车体扫掠足迹间距 0.317235 m。同区自然短段可能部分重叠。正式冻结与后续工作进程保存 `opens.log`，可核查实际打开的几何、图像和软件路径。

[独立参考开发与回归](reference_dev.json)登记标签数量及三张发布深度的坐标校准。开发候选按固定顺序检查 120/204 条诊断路径，取得 8 条确通和 8 条确阻，耗时 114.16 s。公开回归 64 条耗时 133.27 s。两类路径各有独立的无标签输入文件和仅供评分读取的真值文件。

## H 和 M90 开发与公开回归

两组在相同的 362 个水平机位和旋转上各用 362 帧，272 个共用高位机位的 RGB 和深度摘要一致。H 和 M90 的建图分别耗时 15.28 s 和 13.78 s，实载的支撑三角面为 5764 和 9674 片，障碍面为 16546 和 26996 片。M90 图比 H 多 1362 个空闲列、252 个受阻列，未知列减少 1614 个。两组各将观测地图、碰撞 USD 和构建回执复制到另一宿主目录，独立进程重开后逐三角面摘要和全部 25 条开发路径决定一致。 [两组资产和实际挂载摘要](assets.json)

| 带余量的联合检查 | H 通过 / 受阻 / 未知 | M90 通过 / 受阻 / 未知 | H → M90 误放 | H → M90 误封 |
|---|---:|---:|---:|---:|
| 开发自然 | 0 / 1 / 8 | 0 / 1 / 8 | 0/1 → 0/1 | 0/8 → 0/8 |
| 开发诊断 | 0 / 1 / 15 | 0 / 10 / 6 | 0/8 → 0/8 | 0/8 → 2/8 |
| 旧公开回归 | 0 / 24 / 40 | 1 / 52 / 11 | 0/57 → 1/57 | 0/7 → 2/7 |

开发诊断裸半径正确放行净增 2 条，含余量联合仍为零条放行。旧公开回归裸半径误放从 0/42 增至 3/42，含余量新增误放为 `s3-07`。 [开发逐路径](dev_paths.csv) · [开发汇总](dev_summary.json) · [回归逐路径](regression_paths.csv) · [回归汇总](regression_summary.json)

`s3-07` 独立参考的中心线与地毯侧面相交。发布 OBJ 的 `rug_rug` 四边形 865（零基）含见证三角面，世界 z 为 −1.633 至 +10.599 mm。原 OBJ 双精度有限射线抽查的 5 个横向位置都在 z=+5 mm 命中该边，中心射线交点高于当地参考地面 8.24 mm。H 和 M90 在这 5 个参考点的可比深度为 3 和 81 条，M90 的新增 78 条来自低机位。按 2.5 cm 容差，至少 3 帧支持的点从 0/5 增至 5/5。配对量测也可能来自相邻近地表面。

滤前 TSDF 的 5 条短射线分别命中 1 和 4 次。M90 的 4 个命中面均满足近地面判据，最高 z≤5.919 mm。碰撞导出要求障碍顶高超过 25 mm，两个实载障碍层在这 5 条射线上均无命中。M90 的 3 个见证体素已有 13、14、14 帧占据实测，都在 0–50 mm 的非车体占据层，所在平面格判为空闲。H 在这 3 格的支撑次数均为 0，M90 则为 14、12、10。新增地面支撑使联合决策由拒判转为放行，而参考在两半径上都判碰撞。此例的适用范围是冻结圆柱判据的静态误放，地毯边的实车动力学超出本检查。 [可复算反例及服务器摘要](s3-07.json)

## 正式确认

第二次锁提交 `525e17f849a7bcb5dbfd900238f7f01f342da09b` 后执行。四个隔离进程共用 `d6313f49340099f3177fc7a642fa2a52d2783df47006bce9f685d72a56ee62bd` 签名，退出码均为 0。参考进程壁钟 1167.475 s、峰值 366916 KiB，H 和 M90 独立重开分别为 1.335 s、2.214 s，汇总 0.187 s。三个发布视点各比对 768/768 个点，光轴误差 P90 为 14.231、7.927、13.125 mm。独立复核逐阶段核对锁摘要、父文件、进程和实际打开的路径，再从 CSV 重算地图、实载碰撞和联合三项。 [审核回执](confirm_audit.json)

确认保留 13 条自然路径。诊断池 732 条全部检查，683 条满足确阻条件、49 条为歧义、0 条满足确通条件。按冻结顺序保留前 8 条确阻，诊断确通和误封分母均为 0。自然和诊断合计 21 条，以下分别给出联合三态及误放分母。完整表保留两种半径的地图、实载碰撞、合取、误封和拒判。 [确认逐路径](confirm_paths.csv) · [确认汇总](confirm_summary.json)

| 确认联合检查 | 参考通过 / 受阻 / 未知 | H 通过 / 受阻 / 未知 | M90 通过 / 受阻 / 未知 | H → M90 误放 |
|---|---:|---:|---:|---:|
| 自然裸半径 | 12 / 0 / 1 | 0 / 0 / 13 | 2 / 0 / 11 | 受阻分母为 0 |
| 自然带余量 | 1 / 12 / 0 | 0 / 1 / 12 | 1 / 11 / 1 | 0/12 → 1/12 |
| 诊断裸半径 | 0 / 8 / 0 | 0 / 2 / 6 | 1 / 3 / 4 | 0/8 → 1/8 |
| 诊断带余量 | 0 / 8 / 0 | 0 / 3 / 5 | 1 / 4 / 3 | 0/8 → 1/8 |

自然路径 `natural-0005`、`natural-0010` 在裸半径下正确放行。带余量时，`natural-0010` 的参考最近距离为 224.867 mm，`diagnostic-0009` 的参考中心线与障碍相交。两条的 H 地图和碰撞层均拒判，M90 均放行，实载障碍距离分别为 321.808 和 437.500 mm。

独立 OBJ 重读证实两处都位于 `rug_rug`。`natural-0010` 命中与公开回归 `s3-07` 相同的侧面，`diagnostic-0009` 的中心线经过地毯上表面。两处见证点都高于当地参考地面约 11.883 mm，原三角最高世界 z 分别为 10.599 和 17.286 mm，均低于障碍导出 25 mm 门。M90 的对应体素分别得到 14 和 13 帧占据证据，均落在车体占据带以下的 0–50 mm 层，联合放行计作冻结协议下的误放。两例没有实际驾驶试验。 [两条反例](confirm_misses.json)

## 复跑入口

从 Phase XIV 研究树根运行。将 `PROTOCOL` 设为冻结候选清单时的协议提交 SHA。构建只需完成对应组的 RGB-D 和融合，路径冻结只需旧地图与已提交的协议。`OUT` 使用一个新的运行目录。

```bash
PROTOCOL=fc38e431618cecccac3eb1e7c6f0c00439100447
py=../s20_work/method_baselines/environments/pgsr_r0/bin/python
old=../fly2twin_work/phase13_real2sim/icl
work=../fly2twin_work/phase14_robot_view/icl
main="$work/main_001"
out="$work/physical_manual_$(date +%Y%m%d_%H%M%S)"
old_run="$old/run_001"

"$py" -B -m scripts.phase14.physical freeze \
  --map "$old_run/navigation/map/observed_free_map.npz" \
  --legacy-paths "$old_run/queries/paths.json" \
  --protocol study/phase14/protocol.md --protocol-commit "$PROTOCOL" --out "$out/freeze"

for arm in H M90; do
  "$py" -B -m scripts.phase14.physical build --arm "$arm" \
    --manifest "$main/inputs/$arm/manifest.json" --survey "$main/build/$arm/survey" \
    --out "$out/build_$arm"
done

split=dev
"$py" -B -m scripts.phase14.physical reference --split "$split" \
  --candidates "$out/freeze/result/$split.json" --calibration-run "$old_run" \
  --obj "$old/reference_001/raw/living-room.obj" --world "$old_run/survey/world.json" \
  --basis study/phase13/physical/icl_obj_basis.json --out "$out/reference_$split"

ref="$out/reference_$split/result"
for arm in H M90; do
  "$py" -B -m scripts.phase14.physical predict --split "$split" \
    --asset "$out/build_$arm/result" --paths "$ref/paths.json" --out "$out/${split}_$arm"
done

"$py" -B -m scripts.phase14.physical score --split "$split" \
  --paths "$ref/paths.json" --reference "$ref/reference.json" \
  --h "$out/${split}_H/result/predictions.json" --m90 "$out/${split}_M90/result/predictions.json" \
  --out "$out/score_$split"

"$py" -B -m scripts.phase14.physical verify-table \
  --paths "$out/score_$split/result/paths.csv" --summary "$out/score_$split/result/summary.json"
```

将 `split` 设为 `regression` 可独立复跑旧 64 条路径。开发和回归可将失败阶段重跑至新目录，后续命令引用实际成功的运行目录。预测可将完成的 `build.json`、`map/observed_free_map.npz` 和 `measured_collision.usdc` 拷贝到新目录再重开。

### 确认锁和异目录冷复跑

确认阶段读取 HEAD 已提交的 `study/phase14/confirmation.json`。开始前核验工作树协议、实现、候选清单、已校准的独立几何和两组物理资产的摘要。正式运行采用锁中 `physical_root`，将上面命令的 `out` 改为该路径、`split` 改为 `confirm`，执行参考、两组预测、汇总和复算。三个阶段各保存同一执行签名，并在后续入口核对实际父路径、阶段回执和输出摘要。正式运行目录的候选及两组构建来自第二次锁定前的运行。

冷复跑使用一个独立目录，按上面命令重新冻结候选并构建两组资产。预先复制锁中两个 `build.json` 原始回执作为审核依据，正式原卷可在复制后隐藏。

```bash
formal=$work/physical_formal_001
mkdir -p "$out/sealed_builds"
for arm in H M90; do
  cp "$formal/build_$arm/result/build.json" "$out/sealed_builds/$arm.json"
done
```

将 `split` 改为 `confirm`，在 `reference`、两条 `predict` 和 `score` 命令各加 `--replay-root "$out"`。冷跑核验原始回执的锁定 SHA，并要求候选字节、所选 RGB-D 清单、同组 survey 与 TSDF、地图、碰撞体和配置与锁定组一致。运行计时、目录名以及含路径的父融合回执摘要可与正式运行不同，审计保留两份回执摘要。冷跑各阶段共享独立执行签名，分开保存正式和冷跑的阶段产物。复算 `verify-table` 可直接使用可移交的 CSV 和汇总 JSON。

旧回归反例可先用 `witness-reference` 的 `--path-id s3-07` 重新获得几何，再对两组分别运行 `trace-witness`。已执行的完整命令在正式运行目录下的 `witness_s3-07_r02/launch.json` 和 `trace_s3-07_{H,M90}_r02/launch.json`。
