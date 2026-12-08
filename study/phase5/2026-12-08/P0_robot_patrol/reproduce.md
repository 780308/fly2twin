# P0 复现

在 Fly2Twin 根目录运行。脚本读取已有 Phase II 冻结的 LiDAR 输入，新建独立目录，依次构建地图与路线、导出 USD、在新 CPU PhysX 进程打开并执行、重读碰撞与净距数据、生成 HTML 与 MP4。 [一键入口](run.sh) · [环境盘点](environment_receipt.json)

```bash
phase5_work=../fly2twin_work/phase5_20261208
p0_code=study/phase5/2026-12-08/P0_robot_patrol
"$p0_code/run.sh" "$phase5_work/p0_patrol_repeat"
"$p0_code/run.sh" replay "$phase5_work/p0_patrol_repeat/package" "$phase5_work/p0_patrol_reopen"
../fly2twin_work/environment/native/bin/node "$p0_code/verify_view.cjs" \
  "$phase5_work/p0_patrol_repeat" ../fly2twin_work/progress/.browser "$phase5_work/p0_patrol_browser"
```

基准实验为 `p0_patrol_01`，独立重开为 `p0_reopen_01`。路径可通过 `PATROL_SOURCE`、`PATROL_PYTHON`、`PATROL_FFMPEG` 和 `PATROL_ISAAC_IMAGE` 覆盖。历史输入与输出位置、资产哈希和已验证结果在同一份回执中。检出代码后即可看图和指标表，生成大型本地资产需要回执列出的 Phase II 输入与运行环境。 [验收回执](acceptance.json) · [复现结果与截图](sim/README.md) · [实测输入](map_and_collision/source_manifest.json)
