# E00 调度

在主控上运行 `scheduler.py`。作业目录按节点、任务 ID 和尝试编号隔离。控制器用 rsync 同步脚本与小输入，通过独立进程执行，在退出后回收文件和 SHA-256。使用 Python 3.10 及以上、Bash、rsync、Git。GPU 节点还需要 `nvidia-smi` 与相应的项目环境。实际 GPU 命令选择该节点自己的 Python、CUDA 和 gsplat 扩展。

## 本机运行

在冲刺工作树根目录运行。当前环境的配置和证据文件已存于同级 `fly2twin_work/sprint_20261201/E00_cluster/`。

```bash
export PYTHONDONTWRITEBYTECODE=1
e00_setup="$PWD/study/sprints/2026-12-01/cluster_setup"
e00_evidence="$(dirname "$PWD")/fly2twin_work/sprint_20261201/E00_cluster"
e00_config="$e00_evidence/local_config.json"
e00_task="E00-cpu-$(date -u +%Y%m%dT%H%M%S)"
e00_sha=$(git rev-parse HEAD)
python3 "$e00_setup/scheduler.py" --config "$e00_config" submit "$e00_task" \
  --node gpu6000 --git-sha "$e00_sha" --script "$e00_setup/cpu_probe.sh"
python3 "$e00_setup/scheduler.py" --config "$e00_config" status "$e00_task"
python3 "$e00_setup/scheduler.py" --config "$e00_config" logs "$e00_task"
```

`submit` 返回后就可退出当前终端。探针运行约 8 秒，随后从另一个终端运行 `status` 和 `collect`。回收目录是 `controller/tasks/<task_id>/collected-attempt-<n>/`，其中有 `receipt.json`、原始 stdout/stderr、实际退出码、物件及其 SHA-256。

```bash
python3 "$e00_setup/scheduler.py" --config "$e00_config" collect "$e00_task"
python3 "$e00_setup/scheduler.py" --config "$e00_config" list
```

退出码 0 表示命令成功。退出码 75 表示节点拒绝准入，原因写在 `status.json`。失败作业可用 `retry <task_id>` 重试，默认总尝试上限 2。同步或启动回执中断时使用 `resume <task_id>` 继续同一次尝试。已完成的旧尝试可用 `collect <task_id> --attempt <n>` 回收。节点重启或 supervisor 消失时，控制表会检查原进程 session。子进程仍活动时报告 `ORPHANED_ACTIVE` 并拒绝重试，session 清空后标为 `LOST`。从训练 checkpoint 恢复由任务脚本处理。回收先在临时目录核对任务 ID、尝试编号、Git SHA、任务卡及产物哈希，随后原子发布。重收失败会报告保留的已验证目录和 manifest 哈希。

任务脚本向 `E00_ARTIFACT_DIR` 写回收文件，使用 `E00_TASK_DIR` 访问随任务上传的小输入，并在前台保持其子任务。用 `--input` 上传脚本依赖，用 `--input-manifest` 和 `--weights-manifest` 登记外部数据或权重清单。使用 GNU `sha256sum` 格式编写清单，路径写绝对路径或相对节点 checkout。无 checkout 时为相对任务目录。节点在执行前验证所有清单条目，接受空清单。节点也检查所配置工作树的完整 SHA、已跟踪文件和任务附件哈希。

## GPU 准入

`--gpu <index>` 要求同时提供 `--peak-mib`，估算中包含进程上下文和非 PyTorch 分配。调度器在单节点一个 GPU 作业的基础上再按 GPU UUID 加文件锁，并把空闲显存的 20% 留作余量。主控配置额外协调现有 `fly2twin_work/environment/continuation/gpu.lock`。其他工作节点若已使用项目 GPU 锁，在 `project_gpu_lock` 配置该节点自己的锁路径。GPU 命令继承锁直到退出。已有计算进程、温度高于 78 °C、利用率高于 20%、低于申报磁盘或内存余量都会阻止启动。E00 的本机受控共享探针单独使用 `--allow-shared-gpu`。任务日志存数值探针，`gpu_samples.json` 存周期性设备级采样，短 kernel 的利用率可能落在采样间隔内。

GPU 探针的可执行示例是回收目录对应的 `gpu6000_command.sh` 与 `gpu_probe.py`。本机示例使用已核验的 SM 12.0 扩展快照。远程 GPU 使用本节点匹配的扩展。直接运行 Python 探针时，省略 `E00_GSPLAT_CUDA_SO` 可走 gsplat 自己的扩展加载路径。

## 远程接入

复制 `local_example.json` 到工作数据目录，填入主控状态目录、各节点专用输出目录和对应检出的工作树绝对路径。`ssh_host` 选择已实测成功的别名，`ssh_config` 指向验证过的配置。在各节点指定相同完整 Git SHA，优先走已授权的 Git fetch 或 bundle；本机实测覆盖提交进程退出后重新查询及 rsync 回收。远程 SSH 断开重登需要节点接通后另行验收。

接通后先验证 Bastion 和节点的主机指纹与正常非交互身份，再从同一主控端执行 `ssh -F <config> <alias> 'hostname -f; id; date -Is; exit 17'`，确认收到 17。随后先用 `cpu_probe.sh` 做 16 MiB 产物回收，再按实测环境部署 CUDA 探针。由用户电脑作为可达中转时，可从已验证的 Linux/WSL 终端使用同一控制器，把实例对应 SSH 别名配置到可达节点。首轮服务端仓库及产物路径应与本机工作树、已有任务隔离。
