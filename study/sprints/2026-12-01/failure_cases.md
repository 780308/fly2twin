# 失败、反例与恢复

表内区分程序故障、数值解的限制和条件未满足。保留原始失败记录，再从新运行目录或正常断点验证恢复。

| 阶段 | 怎么发现 | 处理与剩余限制 |
| --- | --- | --- |
| 集群/权重 | 远端两台经堡垒机在 SSH 认证前超时。Omega 固定版本返回 401，找不到已批准的本地权重。 | 本机串行完成技术实验，等待可达的 SSH 路径与权重授权。第 7 天本地首次 CPU 作业因当前工作树有改动返回 75，用干净检出重新提交后回收 2/2 件产物。[SSH](../../../../fly2twin_work/sprint_20261201/day7_closure_01/ssh_recheck.json) · [权重](../../../../fly2twin_work/sprint_20261201/day7_closure_01/omega_access.json) · [失败](../../../../fly2twin_work/sprint_20261201/day7_closure_01/scheduler_receipt.json) · [恢复](../../../../fly2twin_work/sprint_20261201/day7_closure_01/scheduler_clean_receipt.json) |
| 微型深度/展示 | 首次 VGGT 加载缺少 huggingface_hub。另两次在教学生成时序和浏览器 MP4 Range 读取上失败。 | 新运行选用既有依赖；重跑教学步骤，补上 Range 后验证实际视频跳播。历史 D 第 248 帧近景漂浮物仍可在固定视角看到。[重试日志与浏览器验收](experiments/E01_pipeline/README.md) · [第 248 帧](../../../reports/truck_refined/figures/truck-fixed-248.jpg) |
| 相机与 BA | 首次原生 BA 读取绑定的 gauge 属性时误当函数调用。全局解重投影正常，三条相邻边却翻转。 | 换新目录完成原生固定/放开焦距四臂，实测观测 ID 不变。四臂均触及 40 次迭代上限，Ceres 给出可用解并标记 NO_CONVERGENCE。全局三处跳变仍在。具体发生在哪个内部阶段需另加逐阶段记录。[首次退出](../../../../fly2twin_work/sprint_20261201/d3_ba_cpu_01/console.log) · [四臂结果](experiments/day3_ba/frontend_study.md) |
| 深度与回访 | 历史 B 的 K007 出现负尺度先验；不同后端有不同原生网格。D40 回访的中位点面残差会随重新匹配而改变。 | 用有效重叠约束连接 B 的 K007。在 D 比较相同网格且共同有效的像素；另报各管线全域。回访分别报告相同对应点和重新配对的结果。40 图首窗探针的降低网格和卸载须单列。[窗口实测和合成反例](experiments/day4_depth/depth_scale_fusion_study.md) |
| 融合参数兼容 | 新诊断字段可能使既有第二天的逐文件回放比较失败；低置信分位数筛选的通过数与高于中位数的像素数不是同一个分母。 | 给研究诊断显式开关，保留原默认输出；新实现把完整 D 重跑，225,802 个点、9/10 个文件逐字节一致，唯一差异是报告中的耗时。新旧研究臂的初始化哈希再次逐一核对。[默认回放校验](../../../../fly2twin_work/sprint_20261201/d5_fusion_compat_default/replay_checks.json) |
| 3DGS 筛选 | 第一次重开因为上个 GPU 作业的利用率采样仍高而推迟。关增密的 PSNR 升高，但深度命中、SSIM 和 LPIPS 退步。 | 复查资源后从已有训练结果重开。11 份 PLY、55 次固定视角均校验。单种子、单片段筛选未产生可据以提升全场配置的候选。[训练、资源与最差帧](experiments/day5_gaussian/fusion_3dgs_study.md) |
| Isaac 物理 | 首次 USD 构造遇到向量类型错误；第二次只匹配了空射线，20 条中仅 8 条相符。USD 文件存在和程序退出都不足以判断碰撞是否生效。 | 显式附接物理场景并推进 24 步后，12 条已知命中与 8 条空射线全部符合预期。第 3 次的碰撞通过后另查出顶点色数组只有一个值；第 4 次绑定全部 34,661 个顶点色，重新验证碰撞。历次尝试各自保留。RTX 截图另修正可写缓存、异步 PNG 完成时机，使用同一最终 USD 生成可完整解码的 800×500 彩色视口图。[截图](figures/isaac-truck.png)[类型错误](../../../../fly2twin_work/sprint_20261201/d6_isaac_01/exception.txt) · [8/20](../../../../fly2twin_work/sprint_20261201/d6_isaac_02/isaac_probe.json) · [20/20](../../../../fly2twin_work/sprint_20261201/d6_isaac_04/isaac_probe.json) |
| 历史材料缺口 | 历史 PGSR Counter 网格后处理触及原 RAM 上限；Truck 官方原视频下载在既有记录中受限；S20 的 F 专属历史 HTML/MP4 未定位。 | 历史结果按各自场景、运行和状态登记，本周以冻结照片、可重载资产与新实验证据验收。[历史审计](day1_audit.md) · [完整登记](experiments/experiment_registry.csv) |
