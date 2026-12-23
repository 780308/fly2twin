"""Check a single signed tar (or all seven) in an empty mount namespace; no raw frames or fit state."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from time import monotonic

from scripts.phase12.runtime import DEFAULT, REPO, environment, gpu, now, read, sandbox, sha, storage, write
from scripts.phase12.runner import lock
from .delivery import STUDY, RUNS
from .__main__ import paths


def unpack(path, target, expected):
    if sha(path)!=expected["archive_sha256"]:
        raise ValueError("The tar does not match the published study")
    with tarfile.open(path,"r:") as t:
        if len(t.getnames())!=expected["n"]:
            raise ValueError("Wrong archive roster")
        for m in t:
            p=Path(m.name)
            if (not m.isfile() or p.is_absolute() or ".." in p.parts or not p.parts
                    or not any(p.is_relative_to(a) for a in expected["paths"])):
                raise ValueError(f"Invalid archive entry {m.name}")
            dst=target/p
            dst.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as inp, dst.open("xb") as output:
                shutil.copyfileobj(inp, output)
    for name, h in expected["key_files"].items():
        if sha(target/name)!=h:
            raise ValueError(f"Unexpected content for {name}")


def worker(folder, group, mode, original):
    import cv2
    import numpy as np
    scene,arm=group.split("_")
    meta=read(STUDY/"evidence/assets.json")[scene]
    base=folder/scene/RUNS[scene]
    forbidden=[original/"delivery",original/"fr1",original/"fr3",original/"icl",
               original.parent/"phase2_20261201",original.parent/"phase12_tum_real2sim_20261217/run_003"]
    if any(p.exists() for p in forbidden):
        raise RuntimeError("Original data or run still mounted")
    cv2.setNumThreads(1)
    result=dict(group=group,mode=mode,pid=os.getpid(),original_mounts_visible=False)
    if arm=="H2":
        model=base/"train/model"
        ident=read(model/"identity.json")
        if ident["iteration"]!=50000 or ident["export_sha256"]!=meta["C"]["export_sha256"]:
            raise ValueError("H2 identity drift")
        for rel,digest in ident["export_sha256"].items():
            if sha(model/"export"/rel)!=digest:
                raise ValueError(f"Unexpected H2 file {rel}")
        if mode=="cpu":
            from scripts.phase10.audit.reopen_assets import scene_manifest
            report=scene_manifest(model/"export/scene.json",base/"survey/survey.npz",None)
            result.update(full=report["full_gaussian"],cameras=report["cameras"],
                          point_cloud=report["point_cloud"],K=report["K"])
        else:
            from types import SimpleNamespace
            import torch
            from scripts.phase9.visual.render_views import gaussian_renderer
            free,total=torch.cuda.mem_get_info()
            if free<2100*2**20:
                raise RuntimeError("Insufficient GPU memory after initialisation")
            torch.cuda.set_per_process_memory_fraction(min(3000*2**20,free-550*2**20)/total)
            torch.cuda.reset_peak_memory_stats()
            with np.load(base/"survey/survey.npz",allow_pickle=False) as d:
                view=SimpleNamespace(K=d["K"],rgb_poses=d["rgb_c2w"],rows=range(len(d["rgb_c2w"])))
            first=meta["A"]["first"]
            source=np.asarray(first["c2w"])
            np.testing.assert_array_equal(view.rgb_poses[first["train"]], source)
            fn, header=gaussian_renderer(model/"export",view,640,480,view.K,near=.05,far=10.)
            x,z,alpha=fn(source)
            torch.cuda.synchronize()
            rgb=np.rint(x*255).astype("u1")
            valid=int(((alpha>=.6)&(z>0)).sum())
            if valid!=meta["C"]["valid"] or not np.isfinite(z).all():
                raise ValueError("Relocated depth support differs")
            result.update(valid=valid,backend=header["renderer"],peak_mib=torch.cuda.max_memory_allocated()/2**20)
            expected_png=meta["C"]["sha256"]
    else:
        from scripts.phase10.audit.reopen_assets import usd_stage
        from scripts.phase9.review_completion.audit_assets import stage_physics
        from .mesh import Mesh
        d=base/arm
        a=read(d/"readback.json")
        stage,_,_,tri,tex,deps=usd_stage(d/"scene/scene.usda")
        if (not stage_physics(stage) or deps!=a["dependencies"] or len(tri)!=a["faces"]
                or tex["sha256"]!=a["atlas"] or sha(d/"scene/measured_collision.usdc")!=meta["physical_sha256"]):
            raise ValueError("USD layers or material drift")
        f=meta[arm]["first"]
        m=Mesh(d/"scene/scene.usda")
        rgb,z,_=m(np.asarray(f["c2w"]),np.asarray(f["K"]),640,480)
        np.testing.assert_array_equal(rgb,cv2.imread(str(d/"first.png"))[:,:,::-1])
        np.testing.assert_allclose(z,np.load(d/"first_z_m.npy",allow_pickle=False),atol=1e-5)
        if int((z>0).sum())!=f["valid"]:
            raise ValueError("Invalid relocated mesh frame")
        result.update(faces=len(tri),dependencies=len(deps),valid=f["valid"],physical_sha256=meta["physical_sha256"])
        expected_png=meta[arm]["first_png_sha256"]
    if arm!="H2" or mode=="cuda":
        path=folder/"reopened.png"
        if not cv2.imwrite(str(path),rgb[:,:,::-1]) or sha(path)!=expected_png:
            raise ValueError("Reopened image differs from the signed PNG")
        result.update(png_sha256=sha(path))
    write(folder/(mode+".json"),dict(result,status="PASS"))


def check(out, cfg, archives, selected, render_c):
    out.mkdir(parents=True)
    meta=read(STUDY/"evidence/artifacts.json")
    original=Path(meta["root"])
    if out==original or out.is_relative_to(original/"delivery"):
        raise ValueError("Use a separate, empty output path")
    root=archives or original/meta["directory"]
    report=dict(pid=os.getpid(),started=now(),source=sha(Path(__file__)),jobs=[])
    for group in selected or [k for k,r in meta["groups"].items() if "archive" in r]:
        info=meta["groups"][group]
        folder=out/group
        folder.mkdir()
        storage(cfg,folder)
        unpack(root/Path(info["archive"]).name,folder,info)
        for mode in (["cpu","cuda"] if render_c and group.endswith("_H2") else ["cpu"]):
            cuda=mode=="cuda"
            env=environment(cfg,folder,cuda)
            env["PXR_WORK_THREAD_LIMIT"]="3"
            cmd=sandbox(cfg,folder,REPO)+[cfg["native_python" if cuda else "cpu_python"],"-B","-m",
                "scripts.phase13.relocate","--worker",group,mode,str(original),"--out",str(folder)]
            log=folder/(mode+".log")
            job=dict(group=group,mode=mode,argv=cmd,log=str(log),started=now(),archive_sha256=info["archive_sha256"])
            report["jobs"].append(job)
            def run():
                if cuda:
                    job["gpu_before"]=gpu()
                    if job["gpu_before"]["free_mib"]<cfg["min_gpu_free_mib"]:
                        raise RuntimeError("Insufficient free GPU memory")
                    shutil.copytree(cfg["extensions"],folder/".cache/extensions")
                start=monotonic()
                with log.open("x") as f:
                    child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
                    job.update(pid=child.pid)
                    write(out/"jobs.json",report)
                    job.update(exit_code=child.wait(),seconds=monotonic()-start)
                write(out/"jobs.json",report)
                if job["exit_code"]:
                    raise RuntimeError(log.read_text()[-1600:])
                job["result"]=read(folder/(mode+".json"))
                print(group,mode,job["result"]["status"],round(job["seconds"],3),flush=True)
            if cuda:
                with lock(Path(cfg["work"])/".phase12-gpu0.lock"):
                    run()
            else:
                run()
    write(out/"jobs.json",dict(report,ended=now(),status="PASS"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--config",type=Path,default=DEFAULT)
    cli.add_argument("--only",nargs="+")
    cli.add_argument("--archives",type=Path)
    cli.add_argument("--render-c",action="store_true")
    cli.add_argument("--worker",nargs=3,help=argparse.SUPPRESS)
    a=cli.parse_args()
    if a.worker:
        worker(a.out,a.worker[0],a.worker[1],Path(a.worker[2]))
    else:
        check(a.out.resolve(),paths(a.config),a.archives,a.only,a.render_c)
