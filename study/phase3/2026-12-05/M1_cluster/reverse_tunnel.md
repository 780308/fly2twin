# Windows 侧准入条件

6000 主控已完成一次探测。Windows 探针复用项目原有配置，检查四个别名的实际登录结果。若 scp 无法取回脚本，可以在 IDE 中打开并下载同一份 [探针](../../../phase2/2026-12-01/M1_cluster/windows_probe.ps1)。PowerShell 命令如下。

```powershell
scp gpu6000:/home/dongxianghong/projects/fly2twin_phase3_20261205/study/phase2/2026-12-01/M1_cluster/windows_probe.ps1 .
if ($LASTEXITCODE -eq 0) { powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\windows_probe.ps1 }
```

只有 Windows 到主控、堡垒机、至少一台工作节点实际登录成功，且既有 Agent 和已核验的主机指纹可用，才进入任务书的临时转发验收。本轮启用与否见 [网络决策](network_decision.md)。远端准入以退出码 17、16 MiB 往返校验、任务断开后存活、原生 CUDA 前后向与真实项目产物回收为依据。
