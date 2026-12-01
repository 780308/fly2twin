#!/usr/bin/env bash
set -eo pipefail
envdir=/home/dongxianghong/projects/s20_work/calibration_environment/li_init_ros1
export PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib" CONDA_PREFIX="$envdir" PYTHONDONTWRITEBYTECODE=1
source "$envdir/setup.bash"
export PYTHONPATH="$(dirname "$0")/scipy_python:$(dirname "$0")/extra_python:$(dirname "$0")/nose_overlay:${PYTHONPATH:-}"
cd "$(dirname "$0")"
catkin_make -C ROS_Compatibility_layer -j2 -DPYTHON_EXECUTABLE="$envdir/bin/python" -DNOSETESTS="$PWD/nose_runner" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 > build.log 2>&1
source ROS_Compatibility_layer/devel/setup.bash
catkin_make -C ROS_Compatibility_layer run_tests -j1 > tests.log 2>&1
catkin_test_results --verbose ROS_Compatibility_layer/build/test_results > results.log 2>&1
