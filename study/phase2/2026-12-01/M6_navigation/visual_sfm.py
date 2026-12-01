"""Recover scene structure from the frozen training frames with fixed camera intrinsics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pycolmap as pc


def run(visual, out):
    out.mkdir(exist_ok=False, parents=True)
    with (visual / "frames.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    image_names = [row["image"] for row in rows]
    train_names = [row["image"] for row in rows if row["spatial_fit"] == "True"]
    camera = json.loads((visual / "camera.json").read_text())
    matrix = np.array(camera["K_pinhole"])
    reader = pc.ImageReaderOptions(camera_model="PINHOLE",
                                    camera_params=",".join(str(v) for v in matrix[[0, 1, 0, 1], [0, 1, 2, 2]]))
    image_dir = visual / "images"
    database = out / "features.db"
    features = pc.FeatureExtractionOptions(num_threads=8, use_gpu=False)
    features.sift.max_num_features = 2000
    pc.extract_features(database, image_dir, image_names=image_names,
                        camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                        extraction_options=features, device=pc.Device.cpu)
    matches = pc.FeatureMatchingOptions(num_threads=8, use_gpu=False)
    verify = pc.TwoViewGeometryOptions()
    verify.ransac.num_threads = 1
    pc.match_sequential(database, matching_options=matches,
                        pairing_options=pc.SequentialPairingOptions(overlap=12, quadratic_overlap=True,
                                                                    loop_detection=False, num_threads=8),
                        verification_options=verify, device=pc.Device.cpu)
    (out / "models").mkdir()
    options = pc.IncrementalPipelineOptions(num_threads=8, random_seed=42, ba_use_gpu=False,
                                            image_names=train_names, ba_refine_focal_length=False,
                                            ba_refine_principal_point=False, ba_refine_extra_params=False,
                                            max_runtime_seconds=240, max_num_models=10,
                                            ba_global_max_num_iterations=30)
    options.mapper.init_min_num_inliers = 60
    options.mapper.init_min_tri_angle = 8
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    models = pc.incremental_mapping(database, image_dir, out / "models", options=options)
    ordered = sorted(models.items(), key=lambda kv: kv[1].num_reg_images(), reverse=True)
    for _, model in ordered:
        assert all(model.images[image_id].name in train_names for image_id in model.reg_image_ids())
    summary = {"pycolmap": pc.__version__, "images": len(rows), "train_images": len(train_names),
               "heldout_images": len(rows) - len(train_names),
               "models": [{"model": model_id, "train_reg": model.num_reg_images(),
                           "points": model.num_points3D(), "mean_reproj_px": model.compute_mean_reprojection_error()}
                          for model_id, model in ordered]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visual", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.visual, args.out)
