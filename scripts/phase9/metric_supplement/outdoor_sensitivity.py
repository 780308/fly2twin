"""Read frozen outputs to check historic exposure and the successful PnP subset."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import write_csv, write_json
from outdoor_complete import HOLDOUT, score_stats
from outdoor_geometry import DISTANCE_BANDS


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def float_values(rows, field):
    return [float(r[field]) for r in rows if r[field]]


def main(run, out):
    centres = read_csv(run/"holdout_centres.csv")
    chords = read_csv(run/"holdout_chords.csv")
    surfaces = read_csv(run/"surface_by_frame.csv")
    pnp = {int(r["frame"]):r for r in read_csv(run/"pnp_outcomes.csv")}
    subset = {
        "all_12": set(),
        "9_excluding_old_S80_and_guard": {957,1060,1064},
        "8_also_excluding_selected_945": {945,957,1060,1064},
        "7_also_excluding_eval_949_953_from_9": {949,953,957,1060,1064},
        "6_also_excluding_945_and_eval_949_953": {945,949,953,957,1060,1064},
    }
    methods = sorted({r["arm"] for r in centres})
    surface_methods = sorted({r["arm"] for r in surfaces})
    records, all_by_case = [], {}
    for key, exclude in subset.items():
        include = set(HOLDOUT) - exclude
        report = {"denominator": len(include), "included": sorted(include), "excluded": sorted(exclude),
                  "camera_and_chord": {}, "surface": {}}
        for arm in methods:
            pair_metrics = {}
            selected = [r for r in centres if r["arm"]==arm and int(r["frame"]) in include]
            for ref in ("FAST_LIO_camera","fixed_RTK_antenna"):
                pairs = [r for r in chords if int(r["frame_a"]) in include and int(r["frame_b"]) in include
                         and r["arm"]==arm and r["reference"]==ref]
                pair_metrics[ref] = {"requested":len(pairs),
                                    "reference_over_1m":sum(r["reference_over_1m"]=="True" for r in pairs),
                                    "percent_abs_relative_error":score_stats(float_values(pairs,"abs_relative_error_percent"))}
            report["camera_and_chord"][arm] = {
                "camera_centre_LIO_m":score_stats(float_values(selected,"LIO_centre_error_m")),
                "camera_LIO_rotation_deg":score_stats(float_values(selected,"LIO_camera_rot_error_deg")),
                "RTK_antenna_m":score_stats(float_values(selected,"RTK_antenna_error_m")),
                "pair_metrics":pair_metrics,
            }
        for arm in surface_methods:
            scene = {}
            for band, low, high in DISTANCE_BANDS:
                errors, denom, frames, occult = [], 0, 0, 0
                for frame in sorted(include):
                    fname = run/f"surface_{arm}_{frame:04d}.npz"
                    if not fname.is_file():
                        continue
                    with np.load(fname) as result:
                        distance = result["reference_distance_m"]
                        value = result["surface_residual_m"]
                        selected = (low <= distance) & (distance < high)
                        paired = selected & np.isfinite(value)
                        errors.extend(value[paired])
                        denom += int(selected.sum())
                        frames += bool(np.any(paired))
                        occult += int((paired & result["suspect_occlusion"]).sum())
                stats = score_stats(errors)
                scene[band] = {"surface_m":stats,"available_reference_tracks":denom,
                               "scored_frames":frames,"suspect_occlusions":occult}
                records.append({"subset":key,"requested_frames":len(include),
                                "method":arm,"band_m":band,"scored_frames":frames,
                                "reference_tracks":denom,"paired":stats["n"],
                                "p50_m":stats["p50"],"p95_m":stats["p95"],
                                "suspect_occlusions":occult})
            report["surface"][arm] = scene
        all_by_case[key] = report
    comparison = []
    for frame in HOLDOUT:
        row = pnp[frame]
        if row["reason"] != "pose_available":
            continue
        with np.load(run/f"surface_trajectory_guided_pnp_{frame:04d}.npz") as data:
            r = data["reprojection_px"]
            r = r[np.isfinite(r)]
        selected = next(r for r in centres if int(r["frame"])==frame and r["arm"]=="trajectory_guided_pnp")
        comparison.append({"frame":frame, "RGB_map_track_candidates":int(row["matched_tracks"]),
                           "PnP_RANSAC_inliers":int(row["inlier_tracks"]),
                           "success_reprojection_candidates":len(r),
                           "success_final_reprojection_under_3px":int((r<=3).sum()),
                           "success_final_reprojection_px":score_stats(r),
                           "FAST_LIO_centre_error_m":float(selected["LIO_centre_error_m"]),
                           "RTK_antenna_error_m":float(selected["RTK_antenna_error_m"]),
                           "FAST_LIO_rotation_error_deg":float(selected["LIO_camera_rot_error_deg"])})
    shared_map = True
    shared_fields = ["track_id","reference_distance_m","surface_residual_m","suspect_occlusion"]
    for frame in HOLDOUT:
        a = run/f"surface_trajectory_guided_pnp_{frame:04d}.npz"
        b = run/f"surface_vendor_axis_calibrated_{frame:04d}.npz"
        if a.exists() != b.exists():
            raise ValueError("unpaired PnP/vendor geometry result")
        if a.exists():
            with np.load(a) as p, np.load(b) as v:
                shared_map &= all(np.array_equal(p[k],v[k],equal_nan=True) for k in shared_fields)
    assert shared_map and len(comparison)==4
    write_json(out/"sensitivity.json", {
        "source_run":run.name,
        "independence": "These subset checks leave the frozen full denominator intact. All subsets can use historical visual outputs; reference measurements are independent of this fit.",
        "results":all_by_case,
        "trajectory_guided_pnp": {
            "successful_frames":comparison,"requested_frames":len(HOLDOUT),"surface_points_equal_to_fixed_vendor_axis_map":shared_map,
            "scope": "The PnP arm only adds a camera pose on 4 frames. Its map-level surface data use the same train-side triangulated metric points and the same fixed FAST-LIO visibility reference; scoring these points does not imply a localized camera.",
        },
    })
    write_csv(out/"sensitivity_surfaces.csv",records)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    main(args.run,args.out)
