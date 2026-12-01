"""Run Fly2Twin's external pose and position-prior BA with the frozen SIFT evidence."""

import argparse
import csv
from pathlib import Path
import json
import shutil
import sqlite3

import numpy as np

from recon.poses.ba import build
from recon.poses.database import MAX_IMAGE_ID
from score_visual_alignment import vendor_cameras


def clean_database(source, target, training):
    shutil.copyfile(source, target)
    with sqlite3.connect(target) as db:
        db.execute("PRAGMA foreign_keys = ON")
        names = dict(db.execute("SELECT name,image_id FROM images"))
        heldout_ids = [(image_id,) for name, image_id in names.items() if name not in training]
        db.execute("CREATE TEMP TABLE excluded (id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO excluded VALUES (?)", heldout_ids)
        for table in ("matches", "two_view_geometries"):
            db.execute(f"DELETE FROM {table} WHERE pair_id / {MAX_IMAGE_ID} IN (SELECT id FROM excluded) "
                       f"OR pair_id % {MAX_IMAGE_ID} IN (SELECT id FROM excluded)")
        db.execute("DELETE FROM frames WHERE frame_id IN (SELECT frame_id FROM frame_data "
                   "WHERE data_id IN (SELECT id FROM excluded))")
        db.execute("DELETE FROM images WHERE image_id IN (SELECT id FROM excluded)")
        assert not list(db.execute("PRAGMA foreign_key_check"))
        assert (db.execute("SELECT COUNT(*) FROM images").fetchone()[0]) == len(training)


def run(visual, clock, sfm, rays, out):
    out.mkdir(exist_ok=False, parents=True)
    with (visual / "frames.csv").open() as file:
        rows = list(csv.DictReader(file))
    camera = json.loads((visual / "camera.json").read_text())
    delta = json.loads((clock / "camera_clock.json").read_text())["selected_offset_s_from_fit"]
    prior, _ = vendor_cameras(rows, camera, np.load(rays), delta)
    used = [row for row in rows if row["spatial_fit"] == "True" and row["image"] in prior]
    c2w = np.repeat(np.eye(4)[None], len(used), axis=0)
    for i, row in enumerate(used):
        c2w[i, :3, :3], c2w[i, :3, 3] = prior[row["image"]]
    data = dict(image_names=[row["image"] for row in used],
                frame_ids=np.array([int(row["raw_rgb_index"]) for row in used]),
                timestamp_ns=np.array([int(row["header_ns"]) for row in used], dtype="i8"),
                blur=np.array([float(row["blur_laplacian"]) < 20 for row in used]),
                K_L=np.repeat(np.array(camera["K_pinhole"])[None], len(used), axis=0), c2w_L=c2w)
    database = out / "train_only.db"
    clean_database(sfm / "features.db", database, set(data["image_names"]))
    metadata = dict(implementation="Fly2Twin recon.poses.ba.build three rounds, SIFT-only reused CPU matching",
                    prior_sigma_m=.05, timing_offset_s=delta, training_frames=len(used),
                    excludes_all_heldout_frames=True, freeze="input prior is conditional pending independent projection")
    (out / "method.json").write_text(json.dumps(metadata, indent=2) + "\n")
    build(data, database, visual / "images", out, sigma=.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visual", type=Path)
    parser.add_argument("clock", type=Path)
    parser.add_argument("sfm", type=Path)
    parser.add_argument("rays", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.visual, args.clock, args.sfm, args.rays, args.out)
