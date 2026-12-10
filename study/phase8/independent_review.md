# Phase VIII 独立复核

复核对象是 TUM Freiburg1 Room 米制重建与 TurtleBot3 Burger 派生动力学车的组合舞台。原始 USD、测量地图和相机数据以只读方式打开。以下预览、短闭环、排练与正式录像对应各自的运行目录。

| Gate | 证据 | 判定 |
| --- | --- | --- |
| 0 场景来源与配准 | 原始 RGB-D 帧、彩色 TSDF、碰撞网格、同一动捕到世界变换和本地接地位置 | 通过 |
| 1 机器人 | 四组官方 CAD、后部球形支撑、独立短闭环的刚体/轮角读回 | 通过 |
| 2 物理 | 正式录像 PhysX 接触日志、独立扫掠及实际接地点的视觉表面核算 | 通过 |
| 3 运动 | 正式录像覆盖静置、前进、转向和停车 | 通过 |
| 4 视频 | H.264 完整解码，1,670 帧逐帧核对录像与求解记录，逐镜视觉抽检 | 通过 |
| 5 独立读回 | 摄制进程退出后重开同一 USD 并完成短闭环 | 通过 |

## 场景与模型

实读 S20 九楼米制 USD 坐标合同、outdoor1 的 717,813 个 Gaussian 和 228,413 个点，以及 Windsor 的 669,540 个 Gaussian 和另一路径下的 116,346 个碰撞面。九楼的 RGB 到地图变换仍为空。outdoor1 与 Windsor 的摄影测量资产沿用各自的工作单位，缺少可复核的米制机器人导航绑定。本轮采用原始 RGB-D、视觉、碰撞及路线均可交叉验证的 TUM 室内小区域。[候选资产实读](../../../fly2twin_work/phase8_20261210/audit_assets_002/candidate_sources.json)

直接从工作盘读取 453 对实际 RGB-D 图像的文件路径和历史登记表。362 对训练数据形成的 TSDF 有 345,681 个顶点和 601,282 个三角形。组合舞台以 1 m 为单位、Z 向上。其顶点、法线、索引与历史 PLY 一致，原始 RGB8 顶点色经 USD `displayColor` 进入 `UsdPreviewSurface`，逆转换最大整数误差为零。历史 RGB-D 配准数据、射线、占据栅格和 USD 的动捕变换一致。地面和障碍仍为 8,184 和 45,756 个三角。20 个物理 prim 的配置与历史导出一致，七个碰撞体保持启用并从展示视图隐藏。[独立 OpenUSD JSON](../../../fly2twin_work/phase8_20261210/audit_assets_002/assets.json) · [候选场景与配准](scene_alignment_report.md)

独立读取包内官方 STL 与 URDF，逐面验证车身、雷达、左右驱动轮的显示顶点符合 CAD 米制转换，保留 96,524、14,566、21,672 和 21,672 个原始面。材质分区逐面覆盖，所有显示部件均隶属各自的物理刚体。后支撑是与动力学一致的半径 6 mm 球体。静止直立时显示包络半径为 0.10454 m，动力学模型守卫半径为 0.12371 m。正式静态预览 01 可辨木地板、蓝色方框、风扇、木墙和场景原有的红色设备，07 能同时辨认左右驱动轮、车身层板和雷达。08 的低角度展示近轮和轮毂，后支撑仍较难从底盘阴影区分。部分视角可见真实重建的阴影和边缘缺口。[原始 RGB 视角对照](../../../fly2twin_work/phase8_20261210/audit_assets_001/source_reference_cameras.jpg) · [静态原生预览联系表](../../../fly2twin_work/phase8_20261210/film_robot_preview_001/preview_contact.webp)

首轮静态图 RGB 标准差仅 0.273/255。补光后，环境候选的镜位仍出现大片未观测区域和挡车碎片。使用实际 RGB-D 视角 170、173、176 附近的取景后，较完整的地板和物件成为画面主体。首轮失败图继续保留。[首轮原生图](../../../fly2twin_work/phase8_20261210/film_environment_preview_001/01_room.png) · [CAD 候选图](../../../fly2twin_work/phase8_20261210/audit_assets_001/candidate_native_views.jpg)

为确认车辆底部，另开原生装配视口，在会话层单独隐藏场景模型。底盘原生图清楚显示双轮、球形支撑和安装座，近景与最终 USD 的 6 mm 支撑半径一致。正式巡航保留场景视觉层和全部物理接触记录。[双轮与支撑图](../../../fly2twin_work/phase8_20261210/film_support_preview_001/02_wheels_and_support.png) · [支撑座近景](../../../fly2twin_work/phase8_20261210/film_support_preview_001/03_support_socket.png)

## 录制前的物理读回

在无 GPU 的新 Isaac Sim 5.0.0 Kit 进程中复用 Phase VI 控制器，按历史 0.52 m 目标闭环运行 14.75 s。1,771 个求解状态实走 0.49460 m，终点误差 17.42 mm。1,692/1,692 个静置后求解步有正支撑力，非地面正冲量为零。使用每个受力接地点对源 TSDF 三角网投垂直线，左、右、后支撑的 2,485、2,579、1,686 个正冲量接地点全部命中视觉表面，绝对高差 P95 分别为 6.58、10.09、8.40 mm。独立栅格重算的最小扫掠净距下界为 0.14581 m，门槛 0.12071 m。[短闭环读回](../../../fly2twin_work/phase8_20261210/audit_reopen_003/readback.json) · [独立接地/净距重算](../../../fly2twin_work/phase8_20261210/audit_reopen_003/contact_alignment_checked.json)

USD 与求解刚体的最大平移差为 5.1 nm，最大转角差为 0.000469 rad，视觉轮相对底盘与其 DOF 角最大差为 0.000459 rad。极小角度变化时，USD 写回可维持前一姿态。初次复核使用统一 0.0001 的平移差和转角门槛，角度检查失败。随后按量纲分别采用 10 μm 与 0.001 rad，后者对应 33 mm 轮胎半径处 0.033 mm 的周缘位移。两次的轨迹和接触日志逐字节一致，也与 Phase VII 未加外观时的原始输出逐字节一致。[初次回执](../../../fly2twin_work/phase8_20261210/audit_reopen_002/readback.json) · [复跑回执](../../../fly2twin_work/phase8_20261210/audit_reopen_003/readback.json) · [Phase VII 历史对照](../../../fly2twin_work/phase7_20261210/p4_tum_001/closed_loop/physx_execution.json)

正式录制和先前排练的逐物理步轨迹与原始接触日志逐字节一致。[独立排练轨迹与接地](../../../fly2twin_work/phase8_20261210/audit_assets_001/rehearsal_contact_alignment.json)

## 正式录制与重新打开

正式记录有 6,680 个连续的 120 Hz 求解状态。实走 1.69320 m，最高前进速度 0.198 m/s，终点误差 22.09 mm，最后 0.5 s 的最大平面速度 0.756 mm/s。实测扫掠净距下界为 0.15089 m，超过 0.12071 m 门槛。地图的未知和占据格均作为阻挡。6,019/6,019 个静置后状态有地面支撑，64,914 条原始接触记录中地面以外的正冲量为零。正式巡航三部件的 23,236 个受力位置均命中视觉表面，左、右轮和后支撑的绝对高差 P95 分别为 6.75、10.76 和 10.34 mm。该范围覆盖已记录的本地路线。[正式轨迹与接触日志独立重算](../../../fly2twin_work/phase8_20261210/audit_reopen_final_001/formal_capture_contact_alignment.json)

录像最终回执在 20:19:31 写入。确认录像容器退出后，20:19:37 启动新的 Isaac Sim 5.0.0 CPU Kit 进程，重新打开同一份 USD，检查显示和碰撞层、实际关节及轮子跟随，并再次运行 14.75 秒闭环。该次轨迹和接触日志与历史 Phase VII 的相同用例逐字节一致。[录制回执](../../../fly2twin_work/phase8_20261210/film_record_001/capture_receipt.json) · [最终新进程的启动时间](../../../fly2twin_work/phase8_20261210/audit_reopen_final_001/started_at.txt) · [最终独立重开回执](../../../fly2twin_work/phase8_20261210/audit_reopen_final_001/readback.json)

## 成片读回

主片为 H.264、1920×1080、30 FPS、55.666667 s。FFmpeg 在启用解码错误中止的条件下读完 1,670 帧，全部呈现时间戳精确匹配 `帧号/30`。每帧关联一个不同的原生 PNG，逐一核对其 SHA-256、Hydra 帧编号、车身和轮关节状态。采样从求解步 0 到 6,676，每四个 120 Hz 求解步读取一次原生帧。每帧对上方 900 行图像作同尺度缩放后对比，8 位 RGB 的最大平均绝对误差为 2.44，误差中位数为 2.09。成片逐帧检查涵盖编码和左上字幕。[主片](../../../fly2twin_work/phase8_20261210/film_delivery_001/robot_patrol_real_scene_final.mp4) · [逐帧独立读回](../../../fly2twin_work/phase8_20261210/audit_media_001/independent_media.json)

抽看 22 个解码帧，覆盖建立镜头、静置起步、前进、显著转向、终点转向和停车。开场可辨认木地板、蓝色地贴、风扇和设备。6.40、9.67 和 12.90 s 能看到车身、雷达和轮毂标记，9.67 s 可同时辨认两个驱动轮。29.53–43.63 s 的抽帧显示车相对地贴行驶并换向，51.67–55.63 s 的结束帧显示停车。对全部原生帧检查相机中心线，环境遮挡为 0/1,670。镜头段内的最大相机平移为 4.94 mm/帧，最大视线方向变化为 0.0114°/帧。1,665 对镜头内相邻帧按 160×90 比较，亮度变化的平均绝对差 P95 为 1.74/255，最大为 3.60/255。抽看的车轮与地面关系连贯，局部画面边缘可见原始重建的缺口和模糊。[22 帧目视复核图](../../../fly2twin_work/phase8_20261210/audit_media_001/contact_sheet.webp) · [相邻帧亮度](../../../fly2twin_work/phase8_20261210/audit_media_001/adjacent_luma.json)

技术副片使用同一次巡航状态并添加轨迹面板。独立完整解码读出 1,670 帧、1760×720、30 FPS 和同样的 55.666667 s。此次实验验收范围是已观测的局部闭环，动态障碍和重规划留作可独立扩展的用例。[技术副片](../../../fly2twin_work/phase8_20261210/technical_001/robot_patrol_technical_demo.mp4) · [技术副片完整解码](../../../fly2twin_work/phase8_20261210/audit_media_001/technical_readback.json)
