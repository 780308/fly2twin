#!/usr/bin/env bash
# Publish a new local live bundle with the exact S20 USD layer stack and controller.
set -euo pipefail
here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
package=$(realpath "${1:?usage: install_bundle.sh P0_PACKAGE EXPERIMENT_JSON NEW_BUNDLE}")
experiment=$(realpath "${2:?frozen patrol experiment JSON}")
bundle=$(realpath -m "${3:?new mounted workspace bundle}")
mkdir "$bundle"
mkdir -p "$bundle/runs" "$bundle/package" "$bundle/scripts/phase6/"{dynamics,scenes} "$bundle/scripts/phase7/"{live,patrol}
for name in s20_patrol_scene.usdc phase6_measured_scene.usdc burger_dynamics.usda model.json costmap.npz scene_validation.json; do
    install -m 0444 "$package/$name" "$bundle/package/$name"
done
install -m 0444 "$experiment" "$bundle/experiment.json"
for name in controller.py cpu_physx.kit robot.py runner.py scene.py safety.py telemetry.py; do
    install -m 0444 "$repo/scripts/phase6/dynamics/$name" "$bundle/scripts/phase6/dynamics/$name"
done
install -m 0444 "$repo/scripts/phase6/scenes/live_sensor.py" "$bundle/scripts/phase6/scenes/live_sensor.py"
install -m 0444 "$repo/scripts/phase7/patrol/patrol.py" "$bundle/scripts/phase7/patrol/patrol.py"
install -m 0444 "$here/live.kit" "$here/live.py" "$bundle/scripts/phase7/live/"
install -m 0555 "$here/launch.sh" "$bundle/scripts/phase7/live/"
(
    cd "$bundle"
    find package scripts -type f -print0 | sort -z | xargs -0 sha256sum
    sha256sum experiment.json
) > "$bundle/inputs.sha256"
(cd "$bundle" && sha256sum --check --quiet inputs.sha256)
