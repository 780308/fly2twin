#!/usr/bin/env bash
set -euo pipefail

run="$(realpath "$1")"
cuda="$(realpath "$2")"
cmake="$(realpath "$3")"
curand="$(realpath "$4")"
lib="$run/sysroot/usr/lib/x86_64-linux-gnu"
includes="$run/sysroot/usr/include"
export PATH="$cuda/bin:/usr/bin:/bin"

"$cmake" -S "$run/upstream/src" -B "$run/full-build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$cuda/bin/ninja" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
    -DCMAKE_PREFIX_PATH="$run/sysroot/usr" \
    -DCMAKE_INCLUDE_PATH="$includes" \
    -DCMAKE_LIBRARY_PATH="$lib" \
    -DCMAKE_CXX_FLAGS="-I$includes" \
    -DCMAKE_CUDA_FLAGS="-I$includes -I$curand" \
    -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCUDART_LIBRARY="$cuda/targets/x86_64-linux/lib/libcudart.so" \
    -DSKBUILD_PROJECT_NAME=habitat-gs \
    -DPython_EXECUTABLE="$cuda/bin/python" \
    -DPYTHON_EXECUTABLE="$cuda/bin/python" \
    -DBUILD_GUI_VIEWERS=OFF \
    -DBUILD_TEST=OFF \
    -DBUILD_WITH_BULLET=OFF \
    -DBUILD_WITH_AUDIO=OFF \
    -DBUILD_WITH_CUDA=ON \
    -DBUILD_ASSIMP_SUPPORT=OFF \
    -DBUILD_WITH_BACKGROUND_RENDERER=OFF \
    -DCMAKE_INSTALL_PREFIX="$run/habitat-package"

"$cmake" --build "$run/full-build" --parallel 6
"$cmake" --install "$run/full-build"
cp -a "$run/upstream/src_python/habitat_sim/." "$run/habitat-package/habitat_sim/"
