# 地图与碰撞面

10 cm LiDAR 体素保留 Phase II 证据。Phase V 将拟合斜面在格内的高度变化纳入机身垂向投影，得到新的二维三态。自由格需要重复地面支持和机身高度带的自由证据。未知和占据均阻塞规划。 [地图统计](map_summary.json) · [来源及哈希](source_manifest.json)

| 地图 | 自由 | 占据 | 未知 | 总数 |
| --- | ---: | ---: | ---: | ---: |
| 原始三维 | 244,958 | 72,047 | 1,194,995 | 1,512,000 |
| Phase V 二维机身高度带 | 5,159 | 3,735 | 28,906 | 37,800 |

![实测 LiDAR 三态地图，自由为青绿、占据为橙色、未知为深蓝灰](tristate_full.png)

在 [膨胀地图](footprint_full.png) 中，浅青色的 1,837 个格可放置 Proxy 中心。地图附有地面高度、坡度、粗糙度、四邻高度差、自由圆直径下界、障碍高度证据和已证净空下界。未知测量保留 NaN，真实台阶高度保持未知。 [坐标与地面依据](../scene_coordinate_audit.md)

USD 重开读回 42,848 个地面三角面、240,036 个障碍三角面，两个碰撞网格的最大顶点偏移均为 0 m。运行产物目录中可独立加载 USD 或读取网格和栅格。 [碰撞面读回](readback.json) · [场景 USD](../../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/scene.usdc) · [碰撞三角面](../../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/collision.npz) · [三态栅格](../../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/occupancy.npz) · [可通行性栅格](../../../../../../fly2twin_work/phase5_20261208/p0_patrol_01/package/traversability.npz)
