#!/usr/bin/env bash
# Each successful take has a stable path. An incomplete take is kept in its own attempt directory.
set -euo pipefail

here=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
repo=$(git -C "$here" rev-parse --show-toplevel)
work=${PHASE10_WORK_ROOT:-$(dirname "$repo")/fly2twin_work}
run=$work/phase10_tum_quality_20261212/run_001
film=$run/film
formal=${PHASE10_FORMAL_DIR:-$film/formal}
display=${PHASE10_DISPLAY_ROOT:-$run/display}
media=${PHASE10_MEDIA_ROOT:-$(dirname "$repo")/s20_work}
py=$media/method_baselines/environments/pgsr_r0/bin/python
ff=$media/method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2
fp=$media/calibration_environment/li_init_ros1/bin/ffprobe
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PHASE10_ISAAC_CACHE=${PHASE10_ISAAC_CACHE:-$film/isaac5_cache}
export PHASE10_DEV_PLAN=$formal/dev_plan.json
mkdir -p "$formal" "$formal/attempts"
cd "$repo"
if [[ -n "${PHASE10_JOB_STATUS:-}" ]]; then
    trap 'status=$?; printf "%s\n" "$status" > "$PHASE10_JOB_STATUS"' EXIT
fi

arm_name() {
    case "$1" in
        M-GS-old|M-GS-new|M-RGB) ;;
        *) printf 'Unknown visual arm %s\n' "$1" >&2; return 2 ;;
    esac
}

capture() {
    local mode=$1 arm=$2 target=$3 attempt
    arm_name "$arm"
    if [[ -e "$target/end_utc.txt" ]]; then
        printf 'Using complete %s\n' "$target"
        return
    fi
    test -s "$formal/camera_plan.json" && test -s "$formal/dev_plan.json"
    "$py" -m scripts.phase10.film.formal assets "$display" "$run/display/atlas_final/layout.npz" "$arm"
    "$py" -m scripts.phase10.film.formal budget "$film"
    attempt=$formal/attempts/$(date -u +%Y%m%dT%H%M%S%N)-$mode-$arm
    printf 'Starting %s %s in %s\n' "$mode" "$arm" "$attempt"
    "$here/run.sh" "$display/$arm/scene.usda" "$mode" "$attempt" "$formal" "$arm"
    ln -s "$(realpath --relative-to="$(dirname "$target")" "$attempt")" "$target"
    printf 'Finished %s\n' "$target"
}

verify() {
    local arm=$1 attempt target
    arm_name "$arm"
    target=$formal/verified/$arm
    if [[ -e "$target/media/media_receipt.json" ]]; then
        printf 'Using verified %s\n' "$target"
        return
    fi
    test -s "$formal/takes/$arm/capture_receipt.json"
    attempt=$formal/attempts/$(date -u +%Y%m%dT%H%M%S%N)-verify-$arm
    if [[ "$arm" == M-GS-old ]]; then
        "$here/verify.sh" "$formal/takes/$arm" "$attempt"
    else
        verify M-GS-old
        "$here/verify.sh" "$formal/takes/$arm" "$attempt" --matched "$formal/takes/M-GS-old" \
            --geometry-cache "$formal/verified/M-GS-old/audit/geometry_cache.json"
    fi
    ln -s "../attempts/$(basename "$attempt")" "$target"
}

case "${1:?Provide preview, capture, verify, score, compare, or summarize}" in
    preview)
        exec 8>"$film/isaac5.lock"
        flock 8
        capture preview "${2:-M-GS-old}" "$formal/preview"
        ;;
    capture)
        exec 8>"$film/isaac5.lock"
        flock 8
        mkdir -p "$formal/takes"
        shift
        if (($# == 0)); then set -- M-GS-old M-GS-new M-RGB; fi
        for arm in "$@"; do capture record "$arm" "$formal/takes/$arm"; done
        ;;
    verify)
        exec 8>"$formal/verify.lock"
        flock 8
        mkdir -p "$formal/verified"
        shift
        if (($# == 0)); then set -- M-GS-old M-GS-new M-RGB; fi
        for arm in "$@"; do verify "$arm"; done
        ;;
    score)
        exec 8>"$formal/score.lock"
        flock 8
        if [[ ! -s "$formal/native_metrics/appearance.json" ]]; then
            attempt=$formal/attempts/$(date -u +%Y%m%dT%H%M%S%N)-score
            "$here/score.sh" "$attempt" \
                "M-GS-old=$formal/takes/M-GS-old" "M-GS-new=$formal/takes/M-GS-new" "M-RGB=$formal/takes/M-RGB"
            ln -s "attempts/$(basename "$attempt")" "$formal/native_metrics"
        fi
        ;;
    compare)
        exec 8>"$formal/compare.lock"
        flock 8
        if [[ ! -s "$formal/comparison/media_receipt.json" ]]; then
            attempt=$formal/attempts/$(date -u +%Y%m%dT%H%M%S%N)-compare
            CUDA_VISIBLE_DEVICES='' "$py" -m scripts.phase10.film.media pair \
                "$formal/takes/M-GS-old" "$formal/takes/M-GS-new" "$attempt" "$ff" "$fp" --dev-plan "$PHASE10_DEV_PLAN"
            ln -s "attempts/$(basename "$attempt")" "$formal/comparison"
        fi
        ;;
    summarize)
        arm_name "${2:?Provide the presentation arm}"
        "$py" -m scripts.phase10.film.formal summarize "$formal" "$2" "${3:?Provide the selection rationale}"
        ;;
    *) exit 2 ;;
esac
