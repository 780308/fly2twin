"""Deliver only the chosen height at each station. Fuse into the common metric world."""
import argparse
from pathlib import Path
import shutil

from scripts.phase12.runtime import files, read, sha, write


def deliver(pool, requests, groups, group, out):
    batch, plan = read(pool/"manifest.json"), read(requests)
    chosen = read(groups)[group]
    lookup = {r["id"]: r for r in batch["frames"]}
    expected = {r["id"]: r for r in plan["frames"]}
    if batch["status"] != "PASS" or batch["K"] != plan["K"] or batch["depth_scale"] != 5000:
        raise ValueError("Wrong sensor batch")
    if (len(chosen) != len(plan["frames"])//2 or len({expected[k]["site"] for k in chosen}) != len(chosen)
            or (group != "P" and len(chosen) != 362)):
        raise ValueError("Each build site must contribute exactly once")
    rows = []
    for key in chosen:
        src = lookup[key]
        row = expected[key].copy()
        if any(src[k] != v for k, v in row.items()) or src["K"] != plan["K"]:
            raise ValueError(f"Wrong acquisition {key}")
        row["sha256"] = {}
        for k in ("rgb", "depth"):
            name = f"{k}/{key}.png"
            if src[k] != name or (pool/name).is_symlink():
                raise ValueError(name)
            (out/k).mkdir(exist_ok=True)
            shutil.copyfile(pool/name, out/name)
            measured = sha(out/name)
            if measured != src["sha256"][k]:
                raise ValueError(f"Corrupted sensor image {name}")
            row[k] = name
            row["sha256"][k] = measured
        rows.append(row)
    write(out/"manifest.json", dict(plan, group=group, frames=rows, range_m=[.5, 6.], scale=5000))
    print(group, len(rows), "independent copies of RGB and metric z")


def geometry(raw, out, rows, poses, K):
    """Phase XIII TSDF, with full (including out-of-range) per-camera readback."""
    import cv2
    import numpy as np
    import open3d as o3d
    from scripts.phase13.survey import dz
    from scripts.phase13.inputs import save_rows

    intrinsic = o3d.camera.PinholeCameraIntrinsic(640,480,K[0,0],K[1,1],K[0,2],K[1,2])
    fusion = o3d.pipelines.integration
    volume = fusion.ScalableTSDFVolume(voxel_length=.025,sdf_trunc=.08,color_type=fusion.TSDFVolumeColorType.RGB8)
    for i,row in enumerate(rows):
        d = dz(raw,row)
        d[d<2500] = 0
        rgb = cv2.cvtColor(cv2.imread(str(raw/row["rgb"])),cv2.COLOR_BGR2RGB)
        if rgb.shape != (480,640,3):
            raise ValueError("Image size mismatch")
        packet = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),o3d.geometry.Image(d),depth_scale=5000,depth_trunc=6.,convert_rgb_to_intensity=False)
        volume.integrate(packet,intrinsic,np.linalg.inv(poses[i]))
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    if len(mesh.triangles)<1000 or not o3d.io.write_triangle_mesh(str(out/"registered_rgbd_tsdf.ply"),mesh):
        raise ValueError("TSDF extraction failed")
    cloud = volume.extract_point_cloud().voxel_down_sample(.033)
    if not o3d.io.write_point_cloud(str(out/"init_cloud.ply"),cloud):
        raise ValueError("Cloud export failed")
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    y,x = np.mgrid[2:480:4,2:640:4]
    rays = np.stack(((x-K[0,2])/K[0,0], (y-K[1,2])/K[1,1], np.ones_like(x)),axis=-1)
    checks = []
    for i in range(len(rows)):
        p = poses[i]
        directions = rays @ p[:3,:3].T
        targets = dz(raw,rows[i])[y,x]/5000.
        path = np.dstack((np.broadcast_to(p[:3,3],directions.shape),directions))
        hit = scene.cast_rays(o3d.core.Tensor(path.astype("f4")),nthreads=4)["t_hit"].numpy()
        valid = (targets>=.5)&(targets<=6.)
        both = valid & np.isfinite(hit)
        median, p90 = np.quantile(abs(hit[both]-targets[both]), [.5,.9]) if both.any() else (None, None)
        checks.append(dict(train=i, valid=int(valid.sum()), paired=int(both.sum()), median_m=median, p90_m=p90))
    save_rows(out/"registration.csv", checks)
    observed = [c for c in checks if c["paired"] >= 100]
    if len(observed) < min(20, len(rows)):
        raise ValueError("Fewer than 20 adequately constrained training views")
    coverage = sum(c["paired"] for c in checks)/sum(c["valid"] for c in checks)
    a, b = np.median([[c["median_m"], c["p90_m"]] for c in observed], axis=0)
    return dict(triangles=len(mesh.triangles), colored_points=len(cloud.points), tsdf_voxel_m=.025,
                tsdf_truncation_m=.08, inspection="all cameras, self-consistency only",
                integrated_calls=len(rows), self_check_frames=len(observed), coverage=coverage, p50_m=a, p90_m=b,
                gate="PASS" if coverage >= .6 and a <= .06 and b <= .20 else "FAIL")


def fuse(raw, out):
    import cv2
    import numpy as np
    from scripts.phase13.survey import dz
    from scripts.phase13.inputs import save_rows
    from scripts.phase13.onboard import K
    from scripts.phase12.appearance import build_layout, open_layout, open_survey
    from time import perf_counter

    cv2.setNumThreads(1)
    t0 = perf_counter()
    bundle = read(raw/"manifest.json")
    rows = bundle["frames"]
    n = len(rows)
    if (bundle["group"] != "P" and n != 362) or [bundle["width"], bundle["height"]] != [640, 480]:
        raise ValueError("Construction budget or camera changed")
    np.testing.assert_array_equal(K, bundle["K"])
    timestamps, subset, evidence, inventory = [], [], [], {}
    for i, row in enumerate(rows):
        t = row["timestamp_s"]
        timestamps.append(t)
        subset.append(dict(frame_id=i, raw_index=i, depth_index=i, rgb=row["rgb"], depth=row["depth"],
                           rgb_s=t, depth_s=t, pose_gap_s=0., group="build", training=True))
        for k in ("rgb", "depth"):
            if row[k] != f"{k}/{row['id']}.png":
                raise ValueError("Unexpected path")
            inventory[row[k]] = row["sha256"][k]
        d = dz(raw, row)
        if np.any((d != 0) & ((d < 2500) | (d > 30000))):
            raise ValueError("Depth did not pass 0.5–6m input filter")
        # Open3D truncates equality at 6.0 m. Count effective pixels as well as supplied samples.
        effective = (d >= 2500) & (d < 30000)
        evidence.append(dict(id=row["id"], frame=i, height_m=row["height_m"], valid=int((d > 0).sum()),
                             integrated=int(effective.sum()), under_1m=int((effective & (d < 5000)).sum())))
    if (len(inventory) != 2*n or files(raw) != dict(inventory, **{"manifest.json": sha(raw/"manifest.json")})
            or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("Wrong files or construction clock")
    ts = out/"survey"
    ts.mkdir()
    save_rows(ts/"frames.csv", subset)
    save_rows(ts/"contributions.csv", evidence)
    poses = np.asarray([r["c2w"] for r in rows], dtype=np.float64)
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1., atol=1e-10)
    np.testing.assert_array_equal(poses[:, 2, 3], [r["height_m"] for r in rows])
    np.savez(ts/"survey.npz", K=K, rgb_c2w=poses, depth_c2w=poses, T_world_from_mocap=np.eye(4),
             train=np.arange(n), holdout=np.array([], dtype=np.int64))
    np.savez(ts/"mapping.npz", c2w=poses, raw_ids=np.arange(n), names=[r["depth"] for r in rows],
             gaps=np.zeros(n), timestamps=timestamps)
    (ts/"raw_inputs.sha256").write_text("".join(f"{v}  {k}\n" for k, v in inventory.items()))
    t1 = perf_counter()
    surface = geometry(raw, ts, subset, poses, K)
    print(surface, flush=True)
    write(ts/"survey.json", dict(scene="icl", dataset_root=str(raw), units="m", depth="optical z /5000",
          floor="fixed calibrated world Z=0, no refit", training_surface=surface,
          metric_registration_gate=surface["gate"], train_frames=n, holdout_frames=0))
    if surface["gate"] != "PASS":
        raise RuntimeError("Inherited reconstruction-registration check failed")
    write(ts/"protocol.json", dict(schema="fly2twin.phase13.build.v1", scene="icl", K=K.tolist(),
          frozen_survey_sha256=files(ts), depth_range_m=[.5, 6.], depth_png_units_per_m=5000, raw_tables=[],
          raw_manifest_sha256=sha(ts/"raw_inputs.sha256"), input_manifest_sha256=sha(raw/"manifest.json"),
          eligible_training_pairs=n, camera_convention="metric Z up, OpenCV right down forward, optical z"))
    t2 = perf_counter()
    build_layout(out, raw)
    layout = open_layout(out, open_survey(out, raw))
    roster = [dict(r, **{k: evidence[r["frame"]][k] for k in ("id", "height_m")}) for r in layout["selected"]]
    save_rows(out/"sources.csv", roster)
    write(out/"audit.json", dict(scene="icl", group=bundle["group"], seconds=dict(inspect=t1-t0, fuse=t2-t1,
          layout=perf_counter()-t2), input_sha256=sha(raw/"manifest.json"), geometry=surface,
          total_m2=layout["total_area_m2"], observed_m2=layout["observed_area_m2"], assigned_m2=layout["assigned_area_m2"],
          atlas_slots=len(roster), low_slots=sum(r["height_m"] == .18 for r in roster),
          low_area_m2=sum(r["assigned_area_m2"] for r in roster if r["height_m"] == .18),
          effective_frames=sum(r["integrated"] > 0 for r in evidence), input_frames=n,
          valid_pixels=sum(r["valid"] for r in evidence), effective_pixels=sum(r["integrated"] for r in evidence)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(required=True)
    for action, positional in ((deliver, ("pool", "requests", "groups", "group")), (fuse, ("raw",))):
        sub = verbs.add_parser(action.__name__)
        sub.set_defaults(action=action)
        for field in (*positional, "out"):
            sub.add_argument(field, type=str if field == "group" else Path)
    parsed = vars(cli.parse_args())
    parsed.pop("action")(**parsed)
