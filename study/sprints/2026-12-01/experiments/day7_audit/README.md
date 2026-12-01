# 重做第 7 天的配对与来源核查

从研究工作树根进入本地项目环境。第一条命令从四份历史模型的训练身份、固定开发相机和逐帧评分重算配对差值。第二条将实验登记的每一行对应到具体配置、日志或结构化运行记录、源代码或源码身份、输入和产物，计算各文件的当前 SHA-256。表中的相对路径以本次冲刺目录为根。

```bash
source scripts/truck/env.sh
s=study/sprints/2026-12-01
audit="$s/experiments/day7_audit"
out=$(mktemp -d "$FLY2TWIN_WORK/sprint_20261201/check-final-XXXXXX")
python "$audit/paired_views.py" "$FLY2TWIN_WORK" "$out/paired"
python "$audit/provenance.py" "$s/experiments/experiment_registry.csv" \
  "$audit/evidence_specs.tsv" "$FLY2TWIN_WORK" "$out/registry_audit.csv"
cmp "$out/registry_audit.csv" "$audit/registry_audit.csv"
(cd "$s" && sha256sum --check --quiet artifacts.sha256)
```

每条历史 Truck 训练记录额外校验相机、划分、输入清单及初始点云的原始 SHA。Counter/S20 旧训练记录校验冻结视图、起始几何并列出当时记录的源码哈希。失败或阻塞项保留失败尝试的证据；如果历史执行只留了参考实现而没有精确代码版本，`source_basis` 标注可追溯范围。重开 PLY、重新读取 USD 或从缓存重做融合的指令在相应专题中。散列一致只说明文件相同，各项研究结论还需复核协议与观测。[完整表](registry_audit.csv) · [技术总报告](../../final_report.md)
