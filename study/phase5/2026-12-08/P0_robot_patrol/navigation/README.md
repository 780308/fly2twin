# 导航配置

`run_config.json` 是 `p0_patrol_01` 实际加载的配置快照。复现入口从 P0 根目录读取等同的源配置。本轮复用四连通 A*，以外接圆和额外 5 cm 的水平余量筛选可行中心；短接段以至多 1 cm 间距验证距离下界。连续执行净距从引擎逐步位姿独立审计。 [实际配置](run_config.json) · [源配置](../navigation.json) · [规划回执和障碍格](planning_receipt.json)

闭环由 5 个非共线航点构成。四条改道在执行前各注入一个障碍格，原路线被安全边界拒绝，再执行替代路线。窄道比较放宽代理半径到 0.42 m 时两端可放置、中间无可行路线。 [航点和路线](../patrol_routes/README.md) · [失败测试矩阵](../failure_tests/results.csv)
