# 工程通行图和配对结果复跑

从 Fly2Twin 根目录执行以下命令，使用独立的新 run ID。脚本复读仅训练 Kinect 深度，使用冻结的严格图及调查资产，在 CPU 上构图，规划并依次运行两个独立 PhysX 实例。原生 Python 取同级工作目录的 environment/native。USD 打包、重开和 PhysX 在本机已缓存 Isaac Sim 5 镜像中以禁用 GPU 的运行时执行。路线图绘制复用本地 Matplotlib 包。

```bash
scripts/phase9/engineering/run.sh eng_reproduce_001
```

正式样本位于同级 fly2twin_work/phase9_20261211。工程图为 eng_map_001，路线 eng_route_002，双臂组合为 eng_t0_assets_002 和 eng_t2_assets_002，实跑为 eng_t0_physx_001 和 eng_t2_physx_001，独立逐步核算 eng_pair_001。打包前保留了绘图依赖遗漏、独立 Python 未加载 USD 库以及宿主 Python 版本不支持 file_digest 的失败尝试。统一入口使用现有绘图包、镜像随附 USD 库和 Python 3.11。 [源码入口](../../../../../scripts/phase9/engineering/run.sh) · [验收结果](results.md)

统一入口实跑 eng_replay_001 已完成。工程图 NPZ、扩展地面观测 NPZ、两臂逐步轨迹 CSV 和两臂接触 CSV 均与正式样本逐字节一致。 [统一复跑产物](/home/dongxianghong/projects/fly2twin_work/phase9_20261211/eng_replay_001) · [源文件指纹](engineering_source.sha256)
