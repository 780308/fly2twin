"""Publish a selected Phase IV Windsor model locally, with frozen capture geometry and real camera readback."""
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import open3d as o3d
from recon.io.ply import read_ply

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
WORK = REPO.parent / "fly2twin_work"
M7 = WORK / "phase2_20261201/m7_video_01"
PHASE = WORK / "phase4_20261208"


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def link(target, path):
    if path.is_symlink() and path.resolve() == target.resolve(strict=True):
        return
    path.symlink_to(os.path.relpath(target.resolve(strict=True), path.parent))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_geometry(model):
    with np.load(model/"export/cameras.npz") as new, np.load(M7/"asset/export/cameras.npz") as old:
        assert new.files == old.files and all(np.array_equal(new[k],old[k]) for k in old)
        ids, cams, K, native = new["frame_ids"], new["c2w"], new["K"], new["resolution"]
    assert sha(model/"export/cloud.ply") == sha(M7/"asset/export/cloud.ply")
    with np.load(model/"video/frames.npz") as new, np.load(M7/"asset/video/frames.npz") as old:
        assert set(new.files)==set(old.files) and all(np.array_equal(old[k],new[k]) for k in old)
        route, displacement, fps, transition = new["c2w_work"], new["lateral_offset_work"], int(new["fps"]), int(new["exploration_starts"])
        assert len(route)==720 and fps==24 and np.max(np.abs(displacement))>0
        # One-second heading change within the acquisition section, independent of appearance.
        forward = route[:transition,:3,2]
        angles = np.degrees(np.arccos(np.clip((forward[fps:]*forward[:-fps]).sum(1), -1, 1)))
        turn = int(np.argmax(angles))
    mesh = o3d.io.read_triangle_mesh(str(M7/"asset/surface/collision.obj"))
    expected = load(M7/"asset/surface/asset.json")["reloaded_collision"]
    assert len(mesh.triangles)==expected["triangles"] and len(mesh.vertices)==expected["vertices"]
    world=o3d.t.geometry.RaycastingScene()
    world.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    hold=load(M7/"prepared/selection.json")["holdout_frame_ids"]
    hits=[]
    for fid in hold:
        j=int(np.flatnonzero(ids==fid)[0]); pose=cams[j]; k=K[j]
        yy,xx=np.mgrid[0:native[1]:8,0:native[0]:8]
        ray=np.stack([(xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(xx)],axis=-1)@pose[:3,:3].T
        packet=np.concatenate([np.broadcast_to(pose[:3,3],ray.shape),ray],axis=-1).astype("f4")
        hit=np.isfinite(world.cast_rays(o3d.core.Tensor(packet))["t_hit"].numpy())
        hits.append(dict(frame=fid,rays=int(hit.size),hits=int(hit.sum())))
    assert all(0<r["hits"]<=r["rays"] for r in hits)
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,avg_frame_rate,nb_read_frames,codec_name,duration","-of","json",
        str(model/"video/walkthrough.mp4")]))["streams"][0]
    assert int(stream["nb_read_frames"])==720 and abs(float(stream["duration"])-30)<.01
    return dict(camera_arrays_identical=True,total_cameras=len(ids),heldout=len(hold),route_arrays_identical=True,
                cadence_fps=fps,transition_frame=transition,turn_start=turn,one_second_heading_change_deg=float(angles[turn]),
                max_side_offset_work=float(np.max(np.abs(displacement))),video=stream,
                vertices=len(mesh.vertices),triangles=len(mesh.triangles),query_grid="every 8th native pixel, first pixel 0",rays=hits)


def package(model,root):
    assert PHASE in model.parents and root.parent==PHASE
    root.mkdir(exist_ok=True); asset=root/"asset"; export=asset/"export"; site=root/"showcase"
    for path in (asset,export,site,site/"windsor"):
        path.mkdir(exist_ok=True)
    geo=verify_geometry(model)
    gs=read_ply(model/"export/gaussians.ply")
    assert all(f"f_rest_{j}" in gs.dtype.names for j in range(45))
    assert all(np.isfinite(gs[k]).all() for k in gs.dtype.names)
    scene=load(model/"export/scene.json")
    assert scene["gaussian_count"]==len(gs)
    for fn in ("gaussians.ply","cloud.ply","cameras.npz","scene.json","preview.splat"):
        link(model/"export"/fn,export/fn)
    if not (export/"web-assets.json").exists():
        # prepare_web resolves the parent of scene.json. Give it a local manifest.
        write(export/"browser-input.json",scene)
        subprocess.run([sys.executable,"-m","viewer.tools.prepare_web","--scene",str(export/"browser-input.json")],check=True)
    high=load(export/"web-assets.json")["high"]
    assert high["gaussians"]==len(gs) and high["shDegree"]==3 and high["sha256"]==sha(export/"high.spz")
    for target,path in [(export,site/"export"),(model/"video",site/"video"),(REPO/"viewer",site/"viewer"),
        (export,site/"windsor/asset"),(M7/"asset/surface",site/"windsor/surface"),
        (REPO/"scripts/truck/web/surface-inspector.js",site/"surface-inspector.js"),
        (REPO/"weekly/2026-11-29/vendor/OrbitControls.js",site/"orbit.js"),
        (model/"evaluation/ply-1024",site/"evaluation"),(HERE.parent/"figures",site/"figures")]:
        link(target,path)
    (site/"surface.html").write_text((REPO/"scripts/truck/web/surface.html").read_text().replace("Truck","Windsor"))
    rows=list(csv.DictReader((model/"evaluation/ply-1024/views.csv").open()))
    assert len(rows)==22
    worst=sorted(rows,key=lambda r:float(r["lpips_alex"]),reverse=True)[:5]
    views=list(dict.fromkeys([2623]+[int(row["frame_id"]) for row in worst]))
    cards="".join(f'<figure><img loading="lazy" src="evaluation/{fid}-pair.jpg" alt="视角 {fid} 的原图、重开渲染与误差"><figcaption>原始视频帧 {fid}</figcaption></figure>' for fid in views)
    for fid in views:
        assert (site/f"evaluation/{fid}-pair.jpg").is_file()
    markup=(HERE/"index.html").read_text().replace("MODEL_DESCRIPTION",html.escape(scene["subtitle"])).replace(
        "GAUSSIAN_COUNT",f'{len(gs):,}').replace("TURN_SECOND",f'{geo["turn_start"]/24:.2f}').replace("VIEW_CARDS",cards)
    (site/"index.html").write_text(markup)
    files=[export/f for f in ("gaussians.ply","cloud.ply","cameras.npz","scene.json","high.spz","scene-web.json","web-assets.json")]
    files += [site/"windsor/surface/collision.obj",site/"windsor/surface/surface.ply",site/"video/walkthrough.mp4",site/"video/frames.npz"]
    receipt=dict(model=str(model),source_root=str(M7),full_sh3=len(gs),web_high=high,geometry=geo,
                selected_worst_by_1024_lpips=[int(r["frame_id"]) for r in worst],sha256={str(f):sha(f) for f in files})
    write(root/"readback.json",receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k in ("model","full_sh3","selected_worst_by_1024_lpips")}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("selected_model",type=Path);cli.add_argument("bundle",type=Path)
    args=cli.parse_args()
    package(args.selected_model.resolve(),args.bundle.resolve())
