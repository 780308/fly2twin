"""Frozen small CPU VGGT windows for C2 and O1. No test RGB is loaded."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from trajectory import similarity

repo = Path(__file__).resolve().parents[3]
work = repo.parent / "fly2twin_work"
sys.path.insert(0, str(repo / "scripts/truck"))
from depth_vggt import prepare_model, images_for_window, run_model, WEIGHT_SHA256, SOURCE_COMMIT
from PIL import Image


def windows():
    for name, stage in [('high','m6_floor9_02'), ('low','m6_floor9_low_01')]:
        folder = work / 'phase2_20261201' / stage / 'visual'
        with (folder/'frames.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['spatial_fit']=='True' and 60 <= int(r['image'][:6]) < 105][::5][:8]
        assert len(rows)==8
        files = [folder/'images'/r['image'] for r in rows]
        hist = Path(os.environ.get('FLY2TWIN_PHASE9_WORK',work/'phase9_20261211'))/'s20_replay_001'/name
        ba = np.load(hist/'measurements.npz')
        e = ba['pose_ns'][0]
        t = (ba['pose_ns']-e)*1e-9
        q = (np.array([int(r['header_ns']) for r in rows])-e)*1e-9
        p = np.stack([np.interp(q,t,v) for v in ba['pos'].T], axis=1)
        rot = Slerp(t,Rotation.from_quat(ba['quat']))(q)
        body_cam = np.array(json.loads((hist/'transforms.json').read_text())['T_imu_from_camera_phaseII'])
        yield name, files, p+rot.apply(body_cam[:3,3]),(rot*Rotation.from_matrix(body_cam[:3,:3])).as_matrix(),'m (FAST-LIO + vendor)'
    rows = json.loads((work/'phase4_20261208/s_ablation_01/S80/input/views.json').read_text())
    rows = [r for r in rows if r['split']=='train'][10:42:4]
    c2w = np.array([r['c2w'] for r in rows])
    yield 'outdoor1',[Path(r['image']) for r in rows],c2w[:,:3,3],c2w[:,:3,:3],'S80 scene units'


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    args=SimpleNamespace(threads=6,source=work/'environment/truck/depth/vggt-original-a288dd0',
                         weights=work/'models/vggt-1b-860abec/model.safetensors',device='cpu',
                         precision='bf16',offload=False)
    model, device, dtype, _ = prepare_model(args)
    results={}
    for name,files,target,ref_r,units in windows():
        with Image.open(files[0]) as f:
            size=f.size
        grid=(294,max(14,round(294*size[1]/size[0]/14)*14))
        images=images_for_window(files,size,grid)
        tensors=run_model(model,images,device,dtype,2,False)
        if any(not np.isfinite(v).all() for v in tensors.values()) or tensors['depth'].min()<=0:
            raise ValueError('invalid depth/poses')
        ext=tensors['extrinsic'].astype(float)
        rot=ext[:,:,:3].transpose(0,2,1)
        centers=-(rot@ext[:,:,3:]).squeeze(2)
        scale,r,tr=similarity(centers[:5],target[:5])
        err=np.linalg.norm(scale*centers@r.T+tr-target,axis=1)
        rel_v=rot[0].T@rot
        rel_ref=ref_r[0].T@ref_r
        angles=Rotation.from_matrix(rel_v.transpose(0,2,1)@rel_ref).magnitude()*180/np.pi
        np.savez_compressed(out/f'{name}.npz',**tensors,reference_centers=target,reference_c2w_R=ref_r)
        results[name]=dict(files=[str(p) for p in files],sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
            image_grid=grid, fit_indices=list(range(5)),reference_check_indices=[5,6,7], units=units,
            scale=scale,residual_each=err.tolist(),relative_rotation_error_deg=angles.tolist(),
            optical_depth_range=[float(tensors['depth'].min()),float(tensors['depth'].max())],
            weights_sha256=WEIGHT_SHA256,source_commit=SOURCE_COMMIT)
        (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        print(name,scale,err[5:],angles[5:],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    main(p.parse_args().output)
