# Source from Bash in the Truck worktree.
truck_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
truck_projects=$(dirname "$truck_repo")
source "$truck_projects/fly2twin_work/environment/activate.sh"
export FLY2TWIN_ROOT="$truck_repo"
export TRUCK_WORK="$truck_projects/fly2twin_work/truck"
export TORCH_HOME="$truck_projects/fly2twin_work/models/torch"
export PYTHONPATH="$truck_repo:$truck_projects/fly2twin_work/environment/truck/metrics"
export PATH="$truck_projects/fly2twin_work/environment/native/bin:$truck_projects/s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin:$PATH"
