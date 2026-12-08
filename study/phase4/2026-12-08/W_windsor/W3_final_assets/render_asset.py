"""Render exported SH3 Gaussians from their camera manifest in a fresh process."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from recon.gaussian.render import render
from recon.geometry.transforms import resize_K
from scripts.reproduction.fit_scene import load_export


@torch.inference_mode()
def main(export, dest, width, requested, reference):
    dest.mkdir(parents=True, exist_ok=False)
    info = json.loads((export/"scene.json").read_text())
    src = export / info["preferred_model"]["path"]
    assert info["preferred_model"]["sh_degree"]==3
    with np.load(export/"cameras.npz") as cams:
        ids, poses, K, native = cams["frame_ids"], cams["c2w"].copy(), cams["K"], cams["resolution"]
    norm=info["world_from_normalized"]
    center=norm["center"]
    scale=norm["work_units_per_normalized_unit"]
    poses[:,:3,3]=(poses[:,:3,3]-center)/scale
    height={512:288, 1024:576}[width]  # Frozen common rasters, including exact quarter-4K height.
    intrinsics=resize_K(K,width,height,*native)
    intrinsics[:,:2,2]+=.5
    selected=requested or [int(i) for i in ids if i not in info["capture_corridor"]["training_frame_ids"]]
    assert len(set(selected))==len(selected) and set(selected).issubset(ids.tolist())
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=load_export(src,center,scale)
    torch.cuda.synchronize()
    load_time=time.perf_counter()-start
    assert len(model["means"])==info["gaussian_count"]
    c2w=torch.tensor(poses,dtype=torch.float32,device="cuda")
    raster=torch.tensor(intrinsics,dtype=torch.float32,device="cuda")
    records=[]
    for fid in selected:
        j=int(np.flatnonzero(ids==fid)[0])
        rgb,_,_=render(model,c2w[j:j+1],raster[j:j+1],width,height,degree=3)
        bgr=np.rint(rgb[0].clamp(0,1).cpu().numpy()[:,:,::-1]*255).astype("u1")
        path=dest/f"{fid}.png"
        if not cv2.imwrite(str(path),bgr):
            raise OSError(path)
        row={"frame":fid,"png_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        if reference is not None:
            old=cv2.imread(str(reference/f"{fid}.png"))
            assert old is not None and old.shape==bgr.shape
            delta=np.abs(old.astype("i2")-bgr.astype("i2"))
            row.update(max_channel=int(delta.max()),mean_channel=float(delta.mean()))
            assert row["max_channel"]<=1 and row["mean_channel"]<.001, (fid,row)
        records.append(row)
    result=dict(source=str(src),reopen_seconds=load_time,wall_seconds=time.perf_counter()-start,gaussians=len(model["means"]),
                device=torch.cuda.get_device_name(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                reference=str(reference) if reference else None,grid=[width,height],frames=records)
    (dest/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("export",type=Path)
    cli.add_argument("new_output",type=Path)
    cli.add_argument("--width",type=int,default=1024,choices=(512,1024))
    cli.add_argument("--frames",nargs="+",type=int)
    cli.add_argument("--reference",type=Path,help="Optional corresponding PNGs from a prior independent render")
    args=cli.parse_args()
    main(args.export.resolve(),args.new_output,args.width,args.frames,args.reference)
