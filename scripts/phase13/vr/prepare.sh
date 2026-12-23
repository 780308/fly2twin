#!/usr/bin/env bash
# Build the upstream and calibrated VR-Robo variants beside a pre-existing Python/CUDA installation.
set -euo pipefail
if (( $# != 4 )); then
    printf 'usage: bash scripts/phase13/vr/prepare.sh <new-build-dir> <VR-Robo> <Python> <CUDA_HOME>\n' >&2
    exit 2
fi
build=$(realpath -m "$1")
source=$(realpath -e "$2")
python=$(realpath -m -s "$3")
cuda=$(realpath -e "$4")
test -x "$python"
repo=$(git rev-parse --show-toplevel)
cd "$repo"
expected=0d519b534158b5abff9246bd3f35a2747f926576
test "$(git -C "$source" rev-parse HEAD)" = "$expected"
git -C "$source" diff --quiet HEAD -- vrrobo_renderer
mkdir "$build"
mkdir -p "$build"/{sources,tmp,site,app-cache,logs}
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= CUDA_HOME="$cuda"
export PATH="$cuda/bin:$PATH" TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2
export TMPDIR="$build/tmp" XDG_CACHE_HOME="$build/app-cache" PIP_DISABLE_PIP_VERSION_CHECK=1
record=(python3 -m scripts.phase13.vr.record)
"${record[@]}" "$build/logs/dependencies.json" -- "$python" -m pip install --no-cache-dir --target "$build/site" --no-deps \
    einops==0.8.1 e3nn==0.5.8 rpyc==6.0.2 plumbum==1.9.0 opt-einsum-fx==0.1.4 opt_einsum==3.4.0
cp -a "$source/vrrobo_renderer/submodules/diff-plane-rasterization" "$build/sources/rasterizer"
cp -a "$source/vrrobo_renderer/submodules/diff-plane-rasterization" "$build/sources/rasterizer-clip"
cp -a "$source/vrrobo_renderer/submodules/simple-knn" "$build/sources/simple-knn"
"${record[@]}" "$build/logs/patch.json" -- patch --batch -d "$build/sources/rasterizer-clip" -p1 \
    -i "$repo/scripts/phase13/vr/camera_clip.patch"
for variant in rasterizer rasterizer-clip simple-knn; do
    if [[ "$variant" == simple-knn ]]; then
        export NVCC_PREPEND_FLAGS='-include cfloat'
    fi
    "${record[@]}" "$build/logs/$variant.json" -- bash -c 'cd "$1" && exec "$2" setup.py build --build-base "$3"' \
        vr "$build/sources/$variant" "$python" "$build/build-$variant"
    unset NVCC_PREPEND_FLAGS
done
knn=("$build/build-simple-knn"/lib.*)
export PYTHONPATH="${knn[0]}:$build/site"
for variant in rasterizer rasterizer-clip; do
    library=("$build/build-$variant"/lib.*)
    "${record[@]}" "$build/logs/import-$variant.json" -- "$python" -c \
        'from pathlib import Path; from scripts.phase13.vr.render import import_upstream; import sys; r = import_upstream(Path(sys.argv[1]), Path(sys.argv[2])); import simple_knn._C; print(r.torch.__version__, r.rasterizer.__file__, simple_knn._C.__file__, r.vr.__file__, sep="\n")' \
        "$source" "${library[0]}"
done
printf 'Loaded both VR-Robo builds. See %s.\n' "$build/logs"
