#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 COMPONENT_OUTPUT_ROOT EIGEN_CERES_PREFIX" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
headers_prefix=$(cd -- "$2" && pwd)
mkdir -p -- "$1"
cd -- "$1"
mkdir -p src

checkout_pin() {
    local destination=$1 url=$2 commit=$3
    if [[ ! -d "$destination/.git" ]]; then
        git init -q "$destination"
        git -C "$destination" remote add origin "$url"
        git -C "$destination" fetch --depth 1 origin "$commit"
        git -C "$destination" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$destination" rev-parse HEAD) == "$commit" ]]
    [[ -z $(git -C "$destination" status --porcelain --untracked-files=no) ]]
}

set -x
checkout_pin src/inloc https://github.com/HajimeTaira/InLoc_demo.git b4c42de09d288f35e65ec0156608c704d6176b4f
git -C src/inloc submodule update --init --depth 1 functions/vlfeat
vlfeat=src/inloc/functions/vlfeat
[[ $(git -C "$vlfeat" rev-parse HEAD) == 1b9075fc42fe54b42f0e937f8b9a230d8e2c7701 ]]
make -C "$vlfeat" -j2 DISABLE_OPENMP=yes dll-all
gcc -std=c11 -O2 -Wall -Wextra -fPIC -shared -I "$vlfeat" \
    "$script_dir/vlfeat_bridge.c" -L "$vlfeat/bin/glnxa64" \
    '-Wl,-rpath,$ORIGIN/src/inloc/functions/vlfeat/bin/glnxa64' -lvl -lm \
    -o libphase17_vlfeat_inloc.so

checkout_pin src/meshloc https://github.com/tsattler/meshloc_release.git c082d2c827b5ac8c7d27fe0f7a2eb83917029301
git -C src/meshloc submodule update --init --depth 1 RansacLib PoseLib
[[ $(git -C src/meshloc/RansacLib rev-parse HEAD) == b952083fcf1b2aea001bf178e010e540ff372889 ]]
[[ $(git -C src/meshloc/PoseLib rev-parse HEAD) == 9c8f3ca1baba69e19726cc7caded574873ec1f9e ]]
g++ -std=c++17 -O1 -DGLOG_USE_GLOG_EXPORT -DGLOG_USE_GFLAGS \
    -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -I src/meshloc/src -I src/meshloc/PoseLib -I src/meshloc/RansacLib \
    -isystem "$headers_prefix/include" -isystem "$headers_prefix/include/eigen3" \
    "$script_dir/meshloc_fixture.cc" src/meshloc/src/absolute_pose_estimator.cc \
    -o meshloc_fixture
./meshloc_fixture > meshloc_fixture.tsv
