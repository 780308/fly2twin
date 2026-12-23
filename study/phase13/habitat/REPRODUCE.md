# Habitat-GS 复查

从 Phase 13 仓库根目录运行。运行根中的 `jobs.jsonl` 保存进程、命令、日志和退出码。现成环境与实验产物在机器上原路径使用，各次重复执行给一个新输出目录。源码固定在 `3cbb7d3bba0a8b1b52fa377275b516f36bd38e10`。样例固定在 `9ea47e0f108f4d57db1087ab1468f320e729e72f`。 [源码](https://github.com/zju3dv/habitat-gs/tree/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10) [样例](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/9ea47e0f108f4d57db1087ab1468f320e729e72f)

```bash
ROOT=/home/dongxianghong/projects/fly2twin_work/phase13_real2sim
RUN="$ROOT/habitat/run_001"
FR1="$ROOT/fr1/run_001"
NATIVE=/home/dongxianghong/projects/fly2twin_work/environment/native/bin/python
USD=/home/dongxianghong/projects/fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python
NAV="$RUN/cpu-build/Release/bin/phase13_habitat_nav"
RECHECK="$(mktemp -d "$RUN/manual_XXXXXX")"
```

## 官方样例路径与 RGB-D

```bash
python3 scripts/phase13/habitat/static_sample.py \
  --nav "$NAV" \
  --navmesh "$RUN/sample/scene64/scene64.navmesh" \
  --episodes "$RUN/sample/scene64/pointnav.json.gz" \
  --out "$RECHECK/static_nav"
```

亲测目录为 `static_nav`。预期看到两段长度 1.040883 和 2.874709 m，以及只改目标高度后的不可达例子。短命令只需 CPU。

亲测无头入口为 `bash "$RUN/run_scene64.sh" "$(basename "$RECHECK")_rgbd"`。这个脚本使用既有驱动库、本轮隔离包装和统一单卡锁，并读取启动显存。GPU 串行窗口由本轮主进程分配。预期看到初始、转 30°、复位三组 PNG 和 NPY。单场景重开的详细日志在 `$RUN/logs/scene64_rgbd_reopen.log`。源码适配入口为 [observe.py](../../../scripts/phase13/habitat/observe.py)。

样例的数据卡为 Apache-2.0。运行目录原始数据 SHA-256 如下。样例、衍生图及完整运行产物在服务器路径保存。仓库纳入自写代码、命令和轻量数值结果。

| 文件 | SHA-256 |
| --- | --- |
| `scene64.gs.ply` | `58ef4a550722878d0a545526342537d842cb0f082cecc9ecfb659aa29f30c257` |
| `scene64.mesh.ply` | `79e9300e4b19266bed1b9a446f42e3ab09fc62767ed29d6a963c4b977ae4675b` |
| `scene64.navmesh` | `64213b7380f22dd7af0c260b6fcea6cdfd4802de3bd3731414a26a822c9fb2a6` |
| `pointnav.json.gz` | `a464d36da08111788f1a78031185f81d906be12ece6ab13d20e8e974efa861f7` |

## TUM 同条件导航

```bash
PYTHONPATH="$USD" "$NATIVE" -m scripts.phase13.habitat.compare \
  --nav "$NAV" \
  --collision-usd "$FR1/navigation/base/measured_collision.usdc" \
  --paths "$FR1/queries/paths.json" --split dev --out "$RECHECK/tum_dev"
```

亲测目录为 `tum_dev`。预期重开 4 个连通岛、3.792 m² 的 NavMesh，并生成 44 行原始请求、投影和路径。用 `--navmesh "$RUN/tum_dev/tum.navmesh"` 取代 `--collision-usd` 可以只重开与查询。实测重开输出与首跑 `paths.json` 逐字节相同。路径共用检查器的输入输出及参考分母见 [静态评测](../physical/README.md)。

## 重建隔离环境

源码版本、子模块指针与目录保留在 `"$RUN/upstream"`。导航组件用 `PathFinder.cpp`、固定 Recast/Detour `6dc1667f580357e8a2154c28b7867bea7e8ad3a7`、Corrade `451284cddcdc91300a59a194a11728e8124cb664`、Magnum `70b0d76fcbb5d6d0fe43b3119446b0045fef64e5` 和 RapidJSON `73063f5002612c6bf64fe24f851cd5cc0d83eef9`。本次 CPU 编译用归档分支重取 Recast、RapidJSON 的相同固定版本。CMake 生成原仓库四个配置文件，并启用 Magnum 的 OpenGL 声明以满足头文件依赖。导航查询不会创建 OpenGL 上下文。

```bash
CMAKE=/home/dongxianghong/projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin/cmake
CUDA=/home/dongxianghong/projects/s20_work/method_baselines/environments/p1_3dgs
"$CMAKE" -S scripts/phase13/habitat -B "$RECHECK/cpu-build" \
  -DCMAKE_BUILD_TYPE=Release -DHABITAT_SOURCE="$RUN/upstream" \
  -DRECAST_SOURCE="$RUN/pinned/recast" -DRAPIDJSON_SOURCE="$RUN/pinned/rapidjson" \
  -DOPENGL_gl_LIBRARY=/usr/lib/x86_64-linux-gnu/libGL.so.1 \
  -DOPENGL_INCLUDE_DIR="$RUN/sysroot/usr/include" \
  -DOPENGL_opengl_LIBRARY="$RUN/sysroot/usr/lib/x86_64-linux-gnu/libOpenGL.so"
"$CMAKE" --build "$RECHECK/cpu-build" --parallel 6
```

完整包的私有编译将 Python 静态插件列表中的 Assimp 项设为受 `BUILD_ASSIMP_SUPPORT` 控制，使可选插件关闭时依赖仍完整。将高斯 CUDA 目标固定架构改为读取 CMake 的 `CMAKE_CUDA_ARCHITECTURES`，允许选择本机 SM 120。构建记录和本地改动留服务器。构建关闭 GUI、Bullet、音频、Assimp 插件和异步 renderer，启用 CUDA 与 EGL，固定 Blackwell SM 120。高斯导入仍需要来自固定 Assimp 子模块的 `contrib/zip/src/miniz.h`。使用目录内解包的 Ubuntu 22.04 OpenGL 头和 GLM 0.9.9.8，读取已有 CUDA 12.8.93 和 cuRAND 头。脚本将 Python 包和 CMake 产物写进当前运行目录。

```bash
bash scripts/phase13/habitat/build_headless.sh "$RUN" "$CUDA" "$CMAKE" \
  "$CUDA/lib/python3.11/site-packages/nvidia/curand/include"
```

现实的构建链日志包含早期配置失败、依赖修复及后续成功。上游仓库根 PRL v1.0 允许个人学术评估，组织项目使用有注册条款。源文件中的既有 Meta MIT 说明与根许可分别保留。Recast/Detour 使用 zlib 许可，Corrade 和 Magnum 的许可直接保留在各自上游目录，RapidJSON 自带 MIT 及第三方声明。服务器不发布这些源码、二进制包和样例原始资产。 [官方根许可](https://github.com/zju3dv/habitat-gs/blob/3cbb7d3bba0a8b1b52fa377275b516f36bd38e10/LICENSE) [Recast 许可](https://github.com/recastnavigation/recastnavigation/blob/6dc1667f580357e8a2154c28b7867bea7e8ad3a7/License.txt) [Corrade 许可](https://github.com/mosra/corrade/blob/451284cddcdc91300a59a194a11728e8124cb664/COPYING) [Magnum 许可](https://github.com/mosra/magnum/blob/70b0d76fcbb5d6d0fe43b3119446b0045fef64e5/COPYING)

## 用本轮 Freiburg1 高斯复查冻结相机

以下命令与实际使用的参数相同。独立建包保留原 INRIA PLY；对导出副本变换位置、四元数和 SH3 各带。输出包含相对路径场景配置、碰撞层、NavMesh 和两个 A 相机。

```bash
OPENBLAS_NUM_THREADS=1 "$NATIVE" -m scripts.phase13.habitat.pack_tum \
  --gaussians "$ROOT/fr1/run_002/train/model/export/gaussians.ply" \
  --navigation "$RUN/tum_dev" --camera-views "$FR1/onboard/views.json" \
  --frames t0412 t0440 --out "$RECHECK/tum_package"
bash "$RUN/run_tum_rgbd.sh" "$(basename "$RECHECK")_tum_rgbd" "$RECHECK/tum_package"
```

亲测目录为 `$RUN/tum_package` 和 `$RUN/tum_rgbd`。第二条命令使用和第一节一致的单卡锁，并采样观测进程使用的显存。读取 `report.json` 核对两种传感器实取的光心与四元数。此处的 A/D RGB 与深度并排图存于 `$RUN/local_review/fr1_same_camera.png`。

## 两个补充场景

采用第二节同一查询入口和 `--split dev`，替换以下输入。共同检查器摘要与 44 条查询的输出分别在表内给出。

| 场景 | 传入的碰撞层 | 传入的路径 | 输出与共用检查 |
| --- | --- | --- | --- |
| Freiburg3 | `$ROOT/fr3/run_001/navigation/base/measured_collision.usdc` | `$ROOT/fr3/run_001/queries/paths.json` | `$RUN/fr3_dev`、`$ROOT/physical/run_001/fr3_dev_d` |
| ICL-NUIM | `$ROOT/icl/run_001/A/scene/measured_collision.usdc` | `$ROOT/icl/run_001/queries/paths.json` | `$RUN/icl_dev`、`$ROOT/physical/run_001/icl_dev_d` |
