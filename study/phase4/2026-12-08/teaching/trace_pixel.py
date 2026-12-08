"""Trace one training pixel through the frozen Windsor fusion and seed-index files."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from recon_core import fusion


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    load_json = lambda p: json.loads((root / p).read_text())
    with (root / "prepared/frame_map.csv").open() as src:
        images = {int(r["frame_id"]): r["path"] for r in csv.DictReader(src)}
    ids = np.array(load_json("prepared/selection.json")["train_frame_ids"])
    cameras = np.load(root / "prepared/cameras.npz")
    native = np.load(root / "fusion/cache/frames.npz")
    assert np.array_equal(native["frame_ids"], cameras["frame_ids"])
    rows = np.searchsorted(native["frame_ids"], ids)
    poses, intrinsics = cameras["c2w"][rows], native["K"][rows]
    depth = np.load(root / "fusion/cache/depth_m.npy", mmap_mode="r")[rows]
    good = np.load(root / "fusion/cache/good.npy", mmap_mode="r")[rows]
    neighbors = fusion.partners(poses)
    vv, uu = [x.ravel() for x in np.mgrid[:depth.shape[1]:2, :depth.shape[2]:2]]
    points, pixels = [], []
    for i in range(len(ids)):
        xyz, keep = fusion.supported_points(i, poses, intrinsics, depth, good, neighbors, vv, uu)
        points.append(xyz)
        pixels.append(np.flatnonzero(keep))
    points = np.concatenate(points)
    counts = np.array(list(map(len, pixels)))
    owners = np.repeat(np.arange(len(ids)), counts)
    pixel_indices = np.concatenate(pixels)
    voxel = load_json("fusion/report.json")["voxel_in_work_units"]
    grid_origin = points.min(0) - voxel / 2
    cells = np.floor((points - grid_origin) / voxel).astype(np.int64)
    key = lambda x: (x[:, 0] << 42) | (x[:, 1] << 21) | x[:, 2]
    _, ix, n = np.unique(key(cells), return_inverse=True, return_counts=True)
    cloud = np.load(root / "fusion/initial.npz")
    seeds = np.load(root / "asset/train/init_indices.npy")
    seed_members = np.isin(ix, seeds)
    # Choose a visible, central first-camera pixel in a multi-observation cell.
    options = np.flatnonzero((owners == 0) & seed_members & (n[ix] >= 3))
    h, w = depth.shape[1:]
    k = options[np.argmin((vv[pixel_indices[options]]-h/2)**2+(uu[pixel_indices[options]]-w/2)**2)]
    i, pix, row = owners[k], pixel_indices[k], ix[k]
    u, v = int(uu[pix]), int(vv[pix])
    members = np.flatnonzero(ix == row)
    center = points[members].mean(0)
    assert len(n)==len(cloud["points"]) and np.allclose(center, cloud["points"][row], rtol=0, atol=2e-7)
    seed = int(np.flatnonzero(seeds == row)[0])
    cfg = load_json("asset/train/config.json")
    means = ((cloud["points"][seeds]-cfg["normalization_center"])/cfg["sfm_units_per_normalized_unit"]).astype(np.float32)
    distances, _ = cKDTree(means).query(means[seed], k=4)
    source = int(ids[i])
    receipt = next(fr for fr in load_json("fusion/report.json")["per_frame"] if fr["id"]==source)
    win = np.load(root / f'depth_bf16/{receipt["window"]}/prediction.npz')
    slot = int(np.flatnonzero(win["frame_ids"]==source)[0])
    zraw = float(win["depth"][slot,v,u,0])
    conf = win["depth_conf"][slot].astype(np.float32)
    assert np.isclose(zraw*receipt["scale"],depth[i,v,u])
    checks = []
    for j in neighbors[i]:
        xyz = (points[k]-poses[j,:3,3]) @ poses[j,:3,:3]
        uv = np.rint((intrinsics[j]@xyz)[:2]/xyz[2]).astype(int)
        inside = bool(xyz[2] > .1 and 0<=uv[0]<w and 0<=uv[1]<h)
        d = float(depth[j,uv[1],uv[0]]) if inside else None
        residual = float(abs(np.log(max(d,1e-6)/xyz[2]))) if inside else None
        checks.append(dict(frame=int(ids[j]),uv=uv.tolist(),projected_z=float(xyz[2]),observed_z=d,
                           abs_log_ratio=residual,accepted=bool(inside and residual<fusion.SUPPORT_LOG_RATIO)))
    accepted = next(s for s in checks if s["accepted"])
    assert sum(s["accepted"] for s in checks)>=min(2, sum(s["observed_z"] is not None for s in checks))
    support = [dict(frame=int(ids[owners[a]]),uv=[int(uu[pixel_indices[a]]),int(vv[pixel_indices[a]])]) for a in members]
    ray = np.linalg.inv(intrinsics[i]) @ [u,v,1.]
    rgb = cloud["colors"][row].astype(float)
    if cloud["colors"].dtype.kind in "ui" or cloud["colors"].max()>1.01:
        rgb /= 255
    record = dict(frame=source,grid=[w,h],pixel_uv=[u,v],window=receipt["window"],window_raw_z=zraw,
                  window_scale=receipt["scale"],confidence=float(conf[v,u]),median_confidence=float(np.median(conf)),
                  work_z=float(depth[i,v,u]),passed_good_mask=bool(good[i,v,u]),ray=ray.tolist(),
                  camera_point=(ray*depth[i,v,u]).tolist(),world_point=points[k].tolist(),
                  c2w=poses[i].tolist(),K=intrinsics[i].tolist(),neighbors=checks,voxel_width=voxel,
                  origin=grid_origin.tolist(),cell=cells[k].tolist(),contributors=support,centroid=center.tolist(),
                  stored_cloud_point=cloud["points"][row].tolist(),cloud_row=int(row),cloud_count=len(n),
                  gaussian_seed_row=seed,total_initial=len(seeds),normalized_mean=means[seed].tolist(),
                  initial_sigma=float(np.mean(distances[1:]**2)**.5),initial_opacity=.1,
                  initial_sh_dc=((rgb-.5)/.28209479177387814).tolist())
    (out/"pixel_trace.json").write_text(json.dumps(record,indent=2)+"\n")
    fig, axes = plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    for ax, fid, uv in zip(axes[:2],[source,accepted["frame"]],[[u,v],accepted["uv"]]):
        image = cv2.cvtColor(cv2.imread(images[fid]),cv2.COLOR_BGR2RGB)
        ax.imshow(image,extent=(-.5,w-.5,h-.5,-.5),aspect="auto")
        ax.scatter(*uv,facecolors="none",edgecolors="#ffec32",s=90,linewidths=1.7)
        ax.set_title(f'Frame {fid}  |  pixel {tuple(uv)}',fontsize=11); ax.set_xlabel("depth-grid column"); ax.set_ylabel("row")
    relative=(points[members]-center)*1000
    axes[2].scatter(relative[:,0],relative[:,2],s=17,color="#357ea0",label="supported samples")
    axes[2].scatter(*((points[k]-center)[[0,2]]*1000),marker="o",facecolors="none",edgecolors="#e25417",s=110,label="traced pixel")
    axes[2].scatter(0,0,marker="+",s=100,color="black",label="initial center")
    axes[2].set(xlabel="delta X (0.001 SfM units)",ylabel="delta Z (0.001 SfM units)",title=f"Cloud row {row} → seed {seed}")
    axes[2].legend(fontsize=8); fig.savefig(out/"pixel_trace.png",dpi=140); plt.close(fig)

    scales = load_json("fusion/scale.json")["windows"]
    names = sorted(scales)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.3,3.3), layout="constrained")
    ax.plot(x,[scales[n]["scale"] for n in names], "o-", label="trajectory + shared frames")
    ax.plot(x,[scales[n].get("trajectory_scale") or np.nan for n in names],"s--",label="trajectory anchors")
    ax.set(xticks=x,xticklabels=names, xlabel="depth window", ylabel="SfM units per predicted unit")
    ax.tick_params(axis="x", labelrotation=35); ax.grid(axis="y",alpha=.25); ax.legend()
    fig.savefig(out/"scale_windows.png",dpi=140); plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m7",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.m7,args.output)
