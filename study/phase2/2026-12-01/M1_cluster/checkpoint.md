# M1 网络首测

运行 `m1_network_01`。在 6000 主机的隔离工作树执行以下命令可采集同口径结果。最后一个参数须使用新的输出文件。

```bash
python3 study/phase2/2026-12-01/M1_cluster/probe.py /tmp/fly2twin-network-new.json
```

2026-12-01 23:23 上海时间，三个目标 TCP 22 均约 5 秒超时。路由查询均选择 wlp4s0，经 192.168.8.1 出站。两台 GPU 的 ssh -G 均解析到计划指定地址及 ProxyJump bastion，堡垒机和两个节点 BatchMode 均退出 255。两台远端的认证、rsync 和 GPU 实验均待验证，实际远端回收为 0/2。当前用户 SSH 配置、known_hosts 权限均为 0600，主控进程没有 SSH agent socket。认证前超时无法判定密钥是否有效。现有调度入口见 `study/sprints/2026-12-01/cluster_setup/scheduler.py`。

用户 Windows 上使用已有 SSH 配置执行以下一行，利用已配置的 gpu6000 别名取回并运行探针。输出 fly2twin-windows-network.json。若 Windows 到 6000 的 scp 也失败，可通过 IDE 下载同目录 windows_probe.ps1 后运行。

```powershell
scp gpu6000:/home/dongxianghong/projects/fly2twin_phase2_20261201/study/phase2/2026-12-01/M1_cluster/windows_probe.ps1 . ; if ($LASTEXITCODE -eq 0) { powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\windows_probe.ps1 }
```

[三条路由、SSH 参数、计时和退出码](../../../../../fly2twin_work/phase2_20261201/m1_network_01/probe.json)
