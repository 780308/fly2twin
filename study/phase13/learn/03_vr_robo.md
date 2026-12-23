# 03　把轮驱状态变成 VR-Robo 机载 RGB

机器人朝左转时，画面里同一个柜子的投影通常向右移动。碰撞查询仍由场景的物理网格处理。论文图 4 把高斯视觉、可接触网格、在线观测和强化学习串在一起。这里先将画面能否随位姿正确变化做成可复查的实验。论文的强化学习和真机迁移结论来自作者的实验。 [VR-Robo 论文 v3 图 4 与第四节](https://arxiv.org/html/2502.01536v3#S4)

## 从仿真步进追到光栅器

```mermaid
flowchart LR
    P[物理步进后底盘状态] --> E[机载外参和坐标转换]
    E --> C[光学 c2w 或位置与四元数]
    C --> W[逆矩阵 w2c 与相机投影]
    G[SH3 高斯 PLY] --> R[高斯光栅器]
    W --> R
    R --> I[RGB 观测]
    I --> F[Fly2Twin 离线 PNG 和逐帧清单]
    I -. 官方流程 .-> N[图像编码和策略的下一步观测]
    P --> M[碰撞与支撑查询]
```

1. `play_gs.py` 从 `env.get_observations()` 取初始观测，循环用 `policy(obs)` 产生命令，然后经 `env.step(actions)` 取得下一次观测。窗口跟随机位是给人观看的外部视角。 [固定提交的步进循环](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_isaaclab/scripts/rsl_rl/play_gs.py#L149)
2. `gs_image_feature` 读取机器人根位置、根四元数与各环境原点。它把固定机载偏移旋入世界坐标，叠加官方训练使用的相机扰动，转换姿态到 Isaac 所称的 `ros` 光学约定，即右、下、前。它同时发送三个道具位置。资产平移会扣除，资产旋转参数旁有 `TODO`。官方取回 `N×3×180×320` RGB 后送到 ViT 编码。 [固定提交的机载观测项](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/tasks/vrrobo/mdp/observations.py#L192)
3. `GSRenderer` 从 `scene/red/green/blue` 载入四个高斯模型，按包围盒裁道具，依次变换中心、对数尺度、`(w,x,y,z)` 四元数和球谐。绿蓝额外矩阵的代码注释写 `+90°`，按列向量乘法实际把 `+X` 转到 `−Y`。每个机位临时移动三组道具。渲染入口先用位置和 `wxyz` 组成 `c2w`，取逆得到 `w2c`，再为 CUDA 矩阵存储转置。固定视野约为 `1.5701 × 1.0260 rad`，图像为 `320×180`。 [官方 `GSRenderer`](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/render_server.py#L143)
4. `gaussian_renderer.render` 从高斯模型取得位置、`exp(scale)`、归一化旋转、`sigmoid(opacity)` 和球谐，把连续椭圆投到图像并按遮挡合成。CUDA 包返回的 RGB 转成每通道 0–255 的整数。 [官方光栅入口](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/gaussian_renderer/__init__.py#L38)

环境轮驱输入是 `xyzw` 顺序的底盘四元数，本轮生产相机清单时已将其转为矩阵。官方渲染函数的四元数输入按 `wxyz`。每次只有一个方向的变换，先分清光学相机在世界的位置和世界点在相机坐标系中的位置，再看内存转置。规范为米、列向量、`+x` 向右、`+y` 向下、`+z` 朝前。

## L2　用位姿和道具改变图像

`preflight_001` 通过官方 `GSRenderer` 与未修改的官方 CUDA 光栅器完成 7 帧。官方 Drive 样例通过 HTTP 和 README 指定的 `gdown` 都没取到，本次使用程序生成的背景墙和三组彩色 SH3 高斯，初始计数为 943＋三组各 62。每组的一个高斯点超出包围盒，官方裁切后各留 61 个。运行时将 `send_tensor` 的图像交给本进程的内存捕获函数，保留原图像输出路径之前的所有操作。 [官方安装与样例说明](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/README.md)

![同一套官方 GSRenderer 的七次真实渲染](../vr/l2_pose_grid.png)

相对起点，水平平移 0.25 m、绕程序场景竖直轴偏航 18° 和返回原位的全图平均灰阶差分别为 12.31、35.88、0。逐个移出红、绿、蓝道具时，原色像素分别减少 2,146、2,164、2,313。相机确实改变了出图，三个道具也各自被画到了图里。

## L3　让轮驱记录驱动同一套高斯光栅器

`render.py` 载入完整高斯 PLY，核对有限值、中心范围、`wxyz` 四元数和 log-scale。球谐 SH3 有 3 个 DC 系数和 45 个其余系数，另有中心 3、尺度 3、四元数 4 和 opacity 1，共 59 个必需字段。Phase XII 文件还带 `nx,ny,nz` 三个占位字段，实读为 62 个。两种结构都接收，渲染器依据旋转和尺度处理高斯。

观测用同一物理 tick 的 `T_world_camera = T_world_base × T_base_camera`。相机转到世界用 `c2w`，投世界中的点用 `w2c = inverse(c2w)`。按 `K` 的 `fx, fy, cx, cy` 构造非对称投影，由 `u = fx·x/z + cx`、`v = fy·y/z + cy` 计算像素。官方 CUDA 的 NDC 转像素函数落到整数中心，调用偏移投影时要给 `cx, cy` 各加半像素。官方 CUDA 核近裁面写死在 0.2，迁移版补丁按同一投影矩阵的近远面检查高斯中心，默认 0.05–10 m。 [官方偏移投影](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/utils/graphics_utils.py#L180) [相机适配代码](../../../scripts/phase13/vr/render.py) [裁剪补丁](../../../scripts/phase13/vr/camera_clip.patch)

程序高斯探针把红点放在 `[-0.012, 0.007, 0.10] m`，图像为 `160×100`，`K` 的前两行为 `[128,0,72.25]` 和 `[0,93,46.75]`。起始图红点按公式应落在 `(56.89, 53.26)`，实测中心 `(56.890, 53.245)`。五个机位中最大误差 0.0154 px，回原位没有不同像素。0.03 m 的绿点和 12 m 的蓝点在默认范围完全消失。放宽到 0.01–15 m 后，控制帧重新出现 214 绿像素和 87 蓝像素。历史 Phase XII 完整模型重开了 3 帧，供接线复查。本轮的新训练模型使用 `fr1/run_002` 的真实物理轮驱记录，按 30 Hz 采样输出 **602/602** 个机载图像。逐帧重开校验后，pilot 的 9 帧和全量运行中相同机位的图像 SHA 完全一致。看 3.433 s 的 `t0412`，可以在三条路线都找出桌沿。直渲高斯把部分网格缺口填满，桌底和桌上的明亮区域出现拖影。这个机位离世界 `z=0` 约 18 cm。同一 PLY 改用 local gsplat 渲染，相同两帧与 VR-Robo 的平均 RGB 差只有 0.0563 和 0.0504 灰阶，拖影在两个光栅器都出现。同一个房间的已有拍摄高度和机器人工作高度可能相差很大。 [本轮 VR-Robo 同机位图与运行账](../vr/README.md#本轮轮驱迁移)

### 动手五分钟

在 Phase XIII 工程根，重新从两个探针输出测红点中心，CPU 就能做这一步。检查 `shifted_intrinsics`，和 `anchor` 比较。下面命令不会重建模型。

```bash
vr_work=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim/vr/preflight_001
vr_python=/home/dongxianghong/projects/s20_work/method_baselines/environments/pgsr_r0/bin/python
PYTHONDONTWRITEBYTECODE=1 "$vr_python" -m scripts.phase13.vr.probe verify \
  "$vr_work/camera_fixture" "$vr_work/camera_clip_normal" "$vr_work/camera_clip_wide" \
  "$(mktemp "$vr_work/tmp/learn-camera-XXXXXX.json")"
```

修改相机的练习可以先在纸上或下面命令实现。它读取已渲染的校准文件，把相机中心沿光学 `+X` 移 0.015 m，重算红点横坐标。将显示 `37.69`，与 `translated` 实测 `37.705 px` 对应。

```bash
PYTHONDONTWRITEBYTECODE=1 "$vr_python" - "$vr_work/camera_fixture" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
p = Path(sys.argv[1])
camera = json.loads((p / 'views.json').read_text())['frames'][0]
point = json.loads((p / 'points.json').read_text())['red_world_xyz']
c2w = np.asarray(camera['c2w'], dtype=float)
c2w[:3, 3] += c2w[:3, 0] * 0.015
scene_point = np.r_[point, 1.0]
optical = (np.linalg.inv(c2w) @ scene_point)[:3]
u, v, z = np.asarray(camera['K']) @ optical
print(round(u / z, 2), round(v / z, 2))
PY
```

**常见误区**　把原始底盘 `xyzw` 当成官方 `wxyz`，画面仍可能有内容，但光轴会旋向其他地方。先用已知世界点和明显的偏移做投影检查。

**自测**　相机主点从 `(72.25, 46.75)` 改到 `(84.25, 37.75)`，保持相机位置和焦距。红点会移动多少？答案是右移 12、上移 9 像素。只改变主点时，每个可见点的解析投影发生同样的二维平移。

**三种运行状态**　离线回放在物理日志写好后出图。在线观测是在每次物理步进后同步取 RGB，再把帧交给消费模块。参与控制还要求策略根据同一步的观测生成下一步动作，并用控制效果评价。Phase XIII 完成了全量离线回放，并在真实物理步的 tick 412、440 各做了一次同步取图。收图之前求解器保持在同一 tick，收图后才开始下一步，离线与同步图的两个机位均为 0 像素差。控制器仍使用既有路径和底盘状态，评价以观察接口与时间一致性为限。 [同步运行与耗时](../vr/README.md#两次仿真步进内的同步观察)

## 把第 2 章的同一台相机移到新房间

[fr3 的 9 次请求](../evidence/wheel_fr3_cameras.json) 来自另一条实际轮驱轨迹，安装外参与第 2 章相同。重开校准后的 VR-Robo 适配器，GPU 投影最大误差 0.000076 px，9/9 有效 RGB。直接读[逐帧对照](../evidence/vr_fr3_low_views.json)的 `summary.gsplat`，同一 PLY 的另一种光栅器只相差 0.04186 灰阶。再看[新房间的车载外观](../physical/exploration.md)。两种算法都能复现拖影，它们的相互一致不能替代实拍验证。
