"""Trace one returned path from its request through visual z, collider rays and swept volume."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from scripts.phase12.runner import lock
from scripts.phase12.runtime import environment, gpu, now, read, revision, sandbox, sha, storage, write


def collision(run, evidence, out):
    import cv2
    import numpy as np
    from .mesh import Mesh, triangles, rays, raycast
    from .onboard import K, BASE_FROM_CAMERA, frame, manifest
    from .physical.geometry import mesh_triangles, SurfaceChecker, line_xy
    from .physical.freeze import HEIGHT, RADIUS
    from scripts.phase12.appearance import write_rgb

    d = read(evidence)
    sample, = [q for q in d["paths"] if q["id"]=="s4-13"]
    if d["inputs"]["queries_sha256"]!=sha(run/"queries/paths.json"):
        raise ValueError("Unexpected frozen query set")
    path = [sample["start"],*sample["waypoints"],sample["goal"]]
    source = run/"A/scene/scene.usda"
    floor, obstacles, layers = mesh_triangles(source)
    surface = SurfaceChecker(floor,obstacles)
    actual = surface.sweep(path,RADIUS)
    if actual != sample["proposed_path_sweep"]["body"] or actual["status"]!="BLOCKED":
        raise ValueError("Did not reproduce s4-13 against the deployed triangles")
    # Sensitivity diagnostic only. No change to the admission algorithm.
    diagnostics = {}
    for low in (.02,.03,.05):
        gap, witness = surface.obstacle_distance(line_xy(path), low, HEIGHT)
        diagnostics[str(low)] = dict(nearest_m=gap,triangle=witness,inside=bool(gap<=RADIUS))
    tri = actual["nearest_triangle"]["obstacle_triangle"]
    base = np.eye(4)
    base[:3,3]=np.asarray(path[0])+[0.,0.,.01]
    # Frozen directed +X segment. The base gets a nominal 10 mm origin height, as in settled fr1.
    np.testing.assert_allclose(np.subtract(path[-1],path[0]), [.4,0,0], atol=1e-8)
    c2w = base @ BASE_FROM_CAMERA
    view = frame("fr3_s4-13",0,c2w,K,split="static_diagnostic",base_c2w=base.tolist())
    request = manifest([view])
    write(out/"request.json", request)
    rgb,z,alpha = Mesh(source)(c2w,K,640,480)
    geom=np.concatenate([floor,obstacles])
    ray_scene=triangles(geom.reshape(-1,3),np.arange(geom.size//3).reshape(-1,3))
    result,z_hit,valid=raycast(ray_scene,c2w,rays(640,480,K))
    indices=result["primitive_ids"].numpy().astype("i8")-len(floor)
    mask=valid & (indices==tri)
    v,u=np.where(mask)
    if not len(u):
        raise ValueError("The disputed face is occluded from this camera")
    i=np.argmin((u-u.mean())**2+(v-v.mean())**2)
    x,y=int(u[i]),int(v[i])
    ray = np.linalg.solve(K,[x,y,1.0])
    hit = c2w[:3,3]+c2w[:3,:3]@ray*z_hit[y,x]
    projected=K@(c2w[:3,:3].T@(hit-c2w[:3,3]))
    np.testing.assert_allclose(projected[:2]/projected[2],[x,y],atol=1e-6)
    # Use barycentric coordinates to independently recover the exact world hit on the identified face.
    a,b=result["primitive_uvs"].numpy()[y,x]
    xyz=(1-a-b)*obstacles[tri,0]+a*obstacles[tri,1]+b*obstacles[tri,2]
    np.testing.assert_allclose(xyz,hit,atol=1e-6)
    write_rgb(out/"A.png",rgb)
    np.savez(out/"surfaces.npz",mesh_z=z,collision_z=z_hit,disputed=mask,obstacle=valid&(indices>=0))
    record = dict(scene="fr3",case_id=sample["id"],use="static exploratory query, no physical integration or GT",
                  base_height_m=.01,camera_height_m=float(c2w[2,3]),pose=view,vertices=obstacles[tri].tolist(),
                  request_hash=sha(out/"request.json"),evidence_hash=sha(evidence),collision=layers["scene_colliders"],
                  sweep=actual,paths=path,radius_m=RADIUS,height_m=HEIGHT,clip_lower_sensitivity_m=diagnostics,
                  pixel=[x,y],triangle_visible_pixels=len(u),ray_camera=ray.tolist(),world_hit_m=hit.tolist(),
                  ray_range_m=float(np.linalg.norm(hit-c2w[:3,3])),collision_z_m=float(z_hit[y,x]),
                  A_z_m=float(z[y,x]) if alpha[y,x]>0 else None,
                  coverage=dict(A=float((alpha>0).mean()),collision=float(valid.mean())))
    write(out/"measured.json",record)
    print("Disputed face",tri,x,y,hit,z_hit[y,x],z[y,x],flush=True)


def gaussian(run,out):
    import numpy as np
    from .observe import sensor
    from scripts.phase12.appearance import write_rgb
    req=read(out/"request.json")
    r,=req["frames"]
    render,backend,depth,model=sensor(run,Path(read(run/"run.json")["raw"]),"C",r,req)
    rgb,z,alpha=render(np.array(r["c2w"]),np.array(r["K"]),640,480)
    valid=(z>0)&(alpha>=.6)
    xy=read(out/"measured.json")["pixel"]
    u,v=xy
    write_rgb(out/"C.png",rgb)
    np.savez(out/"gaussian.npz",z=z,alpha=alpha,valid=valid)
    write(out/"case.json",dict(read(out/"measured.json"),C_z_m=float(z[v,u]) if valid[v,u] else None,
                              C_alpha=float(alpha[v,u]),C_coverage=float(valid.mean()),backend=backend,
                              depth_source=depth,model_sha256=sha(run/"train/model/export/gaussians.ply")))
    print("C",xy,float(z[v,u]),float(alpha[v,u]))


def main(root,out,worker=None):
    run=root/"fr3/run_001"
    data=read(run/"run.json")
    cfg=data["config"]
    evidence=root/"physical/admission_001/pass_01/fr3/dev/admission/admission.json"
    if worker:
        if worker=="collision":
            collision(run,evidence,out)
        else:
            gaussian(run,out)
        return
    out.mkdir(parents=True)
    started=monotonic()
    audit=dict(pid=os.getpid(),started=now(),code=revision(),disk_gib=storage(cfg,out),jobs=[])
    def launch(stage,cuda):
        python=cfg["native_python" if cuda else "cpu_python"]
        env=environment(cfg,out,cuda)
        extra=root/"physical/run_001/site"
        if not cuda:
            env["PYTHONPATH"]=str(extra)+os.pathsep+env["PYTHONPATH"]
        env["PXR_WORK_THREAD_LIMIT"]="3"
        outer=sandbox(cfg,out,Path(data["raw"]))
        if outer[-3]!="--chdir":
            raise ValueError("Unexpected bwrap wrapper")
        worker_args=[python,"-B","-m","scripts.phase13.ray_case","--root",str(root),"--out",str(out),"--worker",stage]
        binds=[]
        for folder in ([run] if cuda else [run,evidence.parent,extra]):
            binds.extend(["--ro-bind",str(folder),str(folder)])
        begin=monotonic()
        with (out/(stage+".log")).open("x") as log:
            cmd=outer[:-3]+binds+outer[-3:]+worker_args
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            rc=p.wait()
        audit["jobs"].append(dict(pid=p.pid,cmd=cmd,exit=rc,seconds=monotonic()-begin))
        write(out/"run.json",audit)
        print((out/(stage+".log")).read_text()[-800:])
        if rc:
            raise SystemExit(rc)
    launch("collision",False)
    with lock(Path(cfg["work"])/".phase12-gpu0.lock"):
        audit["before"]=gpu()
        if audit["before"]["free_mib"]<cfg["min_gpu_free_mib"]:
            raise RuntimeError("GPU below configured reserve")
        shutil.copytree(Path(cfg["extensions"]),out/".cache/extensions")
        launch("gaussian",True)
    audit.update(seconds=monotonic()-started,case_sha256=sha(out/"case.json"),status="PASS")
    write(out/"run.json",audit)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worker",choices=("collision","gaussian"))
    args=p.parse_args()
    main(args.root.resolve(),args.out.resolve(),args.worker)
