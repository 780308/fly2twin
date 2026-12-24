"""Post-hoc localization counterexample. Inspect existing pixels only, after immutable scores."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scripts.phase12.appearance import read_rgb
from scripts.phase12.runtime import read, sha, write
from .quality import depth_counts, prediction
from .sensor.scene import Scene, tensor, pixel_rays
from .support import trace, summarize
from .task_table import cameras, write as table

QUERY, GALLERY = "confirm3_06_h018", "g014_h018"
SAMPLE = np.s_[4::8,4::8]


def extract(scene, run, split, name):
    target = run/"capture"/split/"data"
    frame = cameras(target/"manifest.json")[name]
    if any(sha(target/frame[k])!=frame["sha256"][k] for k in ("rgb","z")):
        raise ValueError("Unauthenticated camera")
    pose = np.array(frame["c2w"])
    direction = pixel_rays(np.array(frame["K"]),640,480) @ pose[:3,:3].astype("f4").T
    origin = np.broadcast_to(pose[:3,3],direction.shape)
    hit = scene.cast.cast_rays(tensor(np.concatenate([origin,direction],axis=2)),nthreads=2)
    z = np.load(target/frame["z"],allow_pickle=False)
    if not np.array_equal(z,hit["t_hit"].numpy()) or not np.all(z>0):
        raise ValueError("The object attribution requires complete, identical reference rays")
    ids = hit["geometry_ids"].numpy()
    masks = {scene.names[k]:ids==k for k in np.unique(ids)}
    if {key:int(block.sum()) for key,block in masks.items()} != frame["visible_material_pixels"]:
        raise ValueError("Different reference surface")
    points = origin[SAMPLE]+direction[SAMPLE]*z[SAMPLE][:,:,None]
    return z,read_rgb(target/frame["rgb"]),points.reshape(-1,3),masks


def review(run, history, out):
    for label in ("A_H","A_M90","C_H","C_M90"):
        if read(run/f"_state/score/confirm/{label}.json")["status"]!="complete":
            raise ValueError("Missing scores")
    out.mkdir(parents=True,exist_ok=False)
    scene = Scene(history/"icl/reference_001/raw",history/"physical/run_001/official_pov_001/living_room_code.tgz",
                  history/"icl/run_001/survey/world.json",2,False)
    material, inputs = [], []
    for split,name in (("confirm",QUERY),("gallery_low",GALLERY)):
        z,image,xyz,masks = extract(scene,run,split,name)
        for arm in ("H","M90"):
            raw = run/"inputs"/arm
            votes = trace(raw,read(raw/"manifest.json")["frames"],xyz)
            mesh = run/"build"/arm/"survey/registered_rgbd_tsdf.ply"
            rel = mesh.relative_to(run/"build"/arm).as_posix()
            if read(run/f"_state/build/{arm}.json")["files"][rel]!=sha(mesh):
                raise ValueError("Wrong baseline mesh")
            surface = o3d.io.read_triangle_mesh(str(mesh))
            distance = o3d.t.geometry.RaycastingScene(nthreads=2)
            distance.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(surface))
            cm = distance.compute_distance(tensor(xyz),nthreads=2).numpy()
            for key,mask in masks.items():
                selected = mask[SAMPLE].ravel()
                inputs.append(dict(run=run.name,scene="icl",id=name,group=arm,part=key,height_cm=18,
                                   **summarize(votes[selected],cm[selected])))
            for prefix in ("A_","C_"):
                tag = prefix+arm
                folder = run/"observe"/("confirm" if name==QUERY else "dev")/tag/(
                    "confirm" if name==QUERY else "gallery")
                row = cameras(folder/"manifest.json")[name]
                pred,valid,rgb,_ = prediction(folder,row)
                for key,mask in masks.items():
                    mse = np.mean(((rgb[mask].astype("f8")-image[mask])/255.)**2)
                    material.append(dict(run=run.name,scene="icl",id=name,asset=tag,part=key,height_cm=18,
                        **depth_counts(z,pred,valid,mask),under_05m=int((mask&(z<.5)).sum()),
                        psnr_db=float(-10*np.log10(max(mse,1.e-12)))))
    table(out/"parts.csv",material)
    table(out/"inputs.csv",inputs)
    write(out/"scope.json",dict(selection="post-hoc misretrieval with one eligible same-yaw gallery view",
          query=QUERY,gallery=GALLERY,source=scene.identity["geometry_sha256"],
          note="Samples are surface diagnostics only. Input votes and TSDF distances refer to the mesh branch.",
          parts=sha(out/"parts.csv"),inputs=sha(out/"inputs.csv")))
    for row in material:
        if row["part"]=="foot_lamp2":
            print(row["id"],row["asset"],"good",row["good"],"out of",row["reference"],
                  "blind",row["under_05m"],"PSNR",round(row["psnr_db"],2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run","history","out"):
        cli.add_argument(name,type=Path)
    cv2.setNumThreads(1)
    review(**vars(cli.parse_args()))
