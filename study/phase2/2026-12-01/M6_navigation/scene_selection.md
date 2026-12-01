# 米制场景盘点首测

`m6_inventory_01` 读取自采 S20 九楼开发窗口 `cal_dev_high_excitation` 的原始 ROS1 bag 索引、RGB 消息头以及已有位姿文本。这一窗口有 89.996 秒，689,593,281 字节。实际 bag 中 USB 相机 1,799 条、LiDAR 900 条、IMU 18,000 条。位姿文本有 899 个时间样本。输入引用与 SHA 可在外部运行目录重查。

逐条对照发现，RGB 消息自身 header 时间戳落在位姿时间范围内的为 0/1,799，bag 记录时间落在范围内的为 1,797/1,799。后者与最近位姿的时间差 P50/P95 为 26.7/87.7 ms，包夹位姿的最大间隔为 322.5 ms。采用 bag 收包时间可以找到邻帧，但要将其用于相机位姿仍须验证采集时钟映射、传输延迟、相机模型和外参。首次分析脚本对零交集求百分位失败，复算对空集输出 null。

已检查项目目录和用户本人的 /data/dongxianghong 数据目录，发现 office_gs_03/04 的历史报告，本次搜索未定位到对应原 bag。九楼仍是候选。此前九楼有历史 USD、栅格及路径探针，来源、时间段、地面、机体膨胀和自由射线仍需分别复核。Truck 的静态 PhysX 结果、公开 Counter 与自采 S20 的场景验收分别登记。

[bag 索引](../../../../../fly2twin_work/phase2_20261201/m6_inventory_01/bag_info.yaml) · [RGB 和位姿逐条时间对照](../../../../../fly2twin_work/phase2_20261201/m6_inventory_01/rgb_pose_checked.json) · [数据指纹](../../../../../fly2twin_work/phase2_20261201/m6_inventory_01/inputs.sha256)

该窗口在冻结清单内属于 CAL_DEV，可用于本次输入诊断。历史记录时基实验对五窗做过整数纳秒分析，物理同步仍待联合运动和曝光依据。后续可对照其既有映射候选和标定残差。[历史时基分析](../../../../../s20_work/calibration_runs/s20_s2_record_clock_20260911T115553Z/report.md)

主场景的占据、PhysX 与两窗 RGB 失配见 [M6 米制导航报告](M6_metric_navigation_scene.md)。独立真实 RGB-D 采集的视觉和碰撞闭环见 [TUM 真实办公室](tum_metric_scene.md)。
