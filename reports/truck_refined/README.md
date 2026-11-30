# Truck 精细化复现

[打开本地演示](http://127.0.0.1:8767/) · [30 秒重建漫游](../../../fly2twin_work/truck/runs/A-da3-15000/video/walkthrough.mp4) · [交互查询静态碰撞表面](http://127.0.0.1:8767/surface.html?run=A-da3-15000)

当前可查看的是用 **DA3 深度**完成的 A、B、D 对照。A 使用公开处理包相机；B 在同一批照片上重估相机；D 固定 B 的匹配数据库，换用增量式求解。A 的 31 张固定开发图平均 17.21 dB，SSIM 0.7016。它的完整资产已在独立进程重画，并通过浏览器视频定位、高斯/点云切换和三角面点击命中检查。场景使用任意工作单位。

| 运行 | 训练 / 开发图 | PSNR（dB） | SSIM | LPIPS Alex ↓ | 高斯数 |
|---|---:|---:|---:|---:|---:|
| A · DA3 | 220 / 31 | 17.21 | 0.7016 | 0.2741 | 526,074 |
| B · DA3 | 220 / 31 | 15.41 | 0.6019 | 0.4234 | 398,956 |
| D · DA3 | 220 / 31 | 16.62 | 0.6815 | 0.3140 | 509,378 |

每组从对应融合点云抽取最多 40,000 个点，seed 42，同一 15,000 步时间表。B 注册了全部图像，但三处相邻朝向跳变达 149°–169°。D 在原匹配数据库上修复了三处跳变，深度多视图支持率由 B 的 71.11% 回到 97.05%。开发图的纹理与遮挡问题仍可见。直接对比第 48 帧的车厢和背景，第 184 帧的尾板和车轮。[帧 48](../../../fly2twin_work/truck/runs/A-da3-15000/evaluation/ply/48-pair.jpg) · [帧 184](../../../fly2twin_work/truck/runs/A-da3-15000/evaluation/ply/184-pair.jpg)

## 查看与复跑

服务器桌面直接打开上方演示。在 VS Code Remote SSH 的“端口”里转发服务器 8767，再打开本机的 127.0.0.1:8767。默认链接使用硬件 WebGL；页面也提供已实测的软件渲染入口。每组均可下载完整 SH3 PLY、融合点云、相机及坐标说明。静态碰撞 OBJ 可在实际射线测试的工作坐标下导入；缺测区域保留孔洞。

```bash
cd /home/dongxianghong/projects/fly2twin_truck
source scripts/truck/env.sh
python -m scripts.truck.run_arm A da3 A-da3-15000 --lpips --video --surface
```

需要重启本地演示服务时，在上述环境中执行 `python -m scripts.reproduction.round2_serve --root "$TRUCK_WORK/showcase" --port 8767`。原服务器进程已在使用该端口时，可直接打开已有服务。

[实测正式计划](experiment_plan.md) · [数据与相机](data.md) · [环境与验证](environment.md) · [前端实验](frontend.md) · [深度与融合](depth.md) · [S20 回查](s20.md)
