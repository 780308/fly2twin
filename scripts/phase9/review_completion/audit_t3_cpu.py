"""Recompute TUM holdout from raw PNGs, independent of the Phase IX scorer."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

A = Path(__file__).resolve().parent
W = A.parents[1]
R = W.parent / 'fly2twin'
P = R / 'study/phase9/2026-12-11'
RUN = A.parent
H = W / 'phase9_20261211'
S = W / 'phase2_20261201/m6_public_rgbd_01/survey'
RAW = S.parent / 'input/rgbd_dataset_freiburg1_room'
F = RUN / 't3_holdout_001'
M = ('T0', 'T2', 'T3')


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reference_depth(file, pose_rgb, pose_z, k, rays, lo, hi):
    image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED).astype('f4') / 5000
    keep = (image >= lo) & (image <= hi)
    t = np.linalg.solve(pose_rgb, pose_z).astype('f4')
    geom = (rays[keep] * image[keep, None]) @ t[:3, :3].T + t[:3, 3]
    geom = geom[(geom[:, 2] >= lo) & (geom[:, 2] <= hi)]
    projected = geom @ k.astype('f4').T
    i, j = np.round(projected[:, :2] / projected[:, 2:]).astype('i4').T
    keep = (i >= 0) & (i < 640) & (j >= 0) & (j < 480)
    image = np.full((480, 640), np.inf, 'f4')
    np.minimum.at(image, (j[keep], i[keep]), geom[keep, 2])
    # OpenCV INTER_NEAREST_EXACT decimates these integer ratios at source indices 2k+1.
    return image[1::2, 1::2]


def valid_poses(ledger, cameras, role, g):
    t = np.array([float(r[role+'_s']) for r in ledger])
    times = g[:, 0]
    poses = np.repeat(np.eye(4)[None, ...], len(t), axis=0)
    poses[:, :3, :3] = Slerp(times, Rotation.from_quat(g[:, 4:]))(t).as_matrix()
    poses[:, :3, 3] = np.column_stack([np.interp(t, times, g[:, k]) for k in [1,2,3]])
    return float(np.max(np.abs(cameras['T_world_from_mocap'] @ poses - cameras[role+'_c2w'])))


def evaluate(ledger, c, ids, paths, per_produced, limits, lpips, mesh):
    from scipy.spatial import cKDTree
    k = c['K']
    y,x=np.indices((480,640), dtype='f4')
    rays = np.stack(((x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones_like(x)),axis=-1).astype('f4')
    sy,sx=np.indices((240,320), dtype='f4')
    rays_resized = np.stack(((sx-159.5)/262.5,(sy-119.5)/262.5,np.ones_like(sx)),axis=-1)
    all_frame=[]
    pooled={a:dict(common=[],pair=[], own=[], psnr=[], lpips=[], nn1=[], nn2=[],tsdf=[]) for a in M}
    max_delta = {'PSNR': 0, 'LPIPS': 0, 'depth_P50_m':0, 'depth_P90_m':0, 'own_count':0, 'common_count':0, 'measured_count':0}
    produced = {(r['arm'],int(r['frame_id'])):r for r in per_produced}
    denom=0
    for f in ids:
        r=ledger[f]
        rgb=cv2.cvtColor(cv2.imread(str(RAW / r['rgb'])), cv2.COLOR_BGR2RGB)
        rgb=cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA).astype('f4')/255
        ref=reference_depth(RAW/r['depth'],c['rgb_c2w'][f],c['depth_c2w'][f],k,rays,*limits)
        valid=np.isfinite(ref)
        denom+=int(valid.sum())
        predicted=[np.load(p/f'{f:03d}.npz') for p in paths]
        own=[valid & (x['alpha']>=.6) & (x['depth']>0) for x in predicted]
        common=np.logical_and.reduce(own)
        pair=own[1]&own[2]
        rs = np.s_[::6,::6]
        mask = common[rs]
        raw_xyz = rays_resized[rs][mask] * ref[rs][mask,None]
        raw_tree = cKDTree(raw_xyz)
        frame={}
        for arm,p,ok in zip(M,predicted,own,strict=True):
            delta=np.abs(p['depth'][common]-ref[common]); p50,p90=np.percentile(delta,[50,90])
            psnr=-10*np.log10(np.mean(np.square(p['rgb']-rgb),dtype='f8'))
            with torch.inference_mode():
                lp=float(lpips(torch.from_numpy(p['rgb']).permute(2,0,1)[None],torch.from_numpy(rgb).permute(2,0,1)[None]))
                lpips.reset()
            check=produced[(arm,int(f))]
            for key, actual, target in [('PSNR',psnr,'psnr_db'),('LPIPS',lp,'lpips_alex'),('depth_P50_m',p50,'depth_common_p50_m'),('depth_P90_m',p90,'depth_common_p90_m'),('own_count',ok.sum(),'depth_own_n'),('common_count',common.sum(),'depth_common_n'),('measured_count',valid.sum(),'depth_measured_pixels')]:
                max_delta[key]=max(max_delta[key],abs(float(actual)-float(check[target])))
            d=pooled[arm]; d['common'].append(delta); d['pair'].append(np.abs(p['depth'][pair]-ref[pair])); d['own'].append(int(ok.sum())); d['psnr'].append(float(psnr)); d['lpips'].append(lp)
            xyz = rays_resized[rs][mask] * p['depth'][rs][mask,None]
            d['nn1'].append(raw_tree.query(xyz)[0]); d['nn2'].append(cKDTree(xyz).query(raw_xyz)[0]);
            import open3d as o3d
            pose = c['rgb_c2w'][f].astype('f4')
            d['tsdf'].append(mesh.compute_distance(o3d.core.Tensor(xyz @ pose[:3,:3].T+pose[:3,3]), nthreads=1).numpy())
            frame[arm]=dict(frame=int(f), p50=float(p50),p90=float(p90),psnr=float(psnr),lpips=lp,own=int(ok.sum()), common=int(common.sum()),measured=int(valid.sum()))
            p.close()
        all_frame.append(frame)
    metrics={}
    for arm,d in pooled.items():
        metrics[arm]={'depth_common_n':sum(map(len,d['common'])),'depth_valid_n':denom,'own_coverage':sum(d['own'])/denom,'own_n':sum(d['own']), **{s+'_p50_p90_m':np.percentile(np.concatenate(d[s]),[50,90]).tolist() for s in ['common','pair','nn1','nn2','tsdf']}, 'psnr_db':float(np.mean(d['psnr'])),'lpips_alex':float(np.mean(d['lpips'])),'worst_psnr':min([f[arm] for f in all_frame],key=lambda r:r['psnr']),'worst_depth_p90':max([f[arm] for f in all_frame],key=lambda r:r['p90']),'visible_points_n':sum(map(len,d['nn1']))}
    a,b=[metrics[n] for n in ('T2','T3')]
    gates={'minimum_common_p50_improvement_fraction':1-b['common_p50_p90_m'][0]/a['common_p50_p90_m'][0],'maximum_own_depth_coverage_drop':a['own_coverage']-b['own_coverage'],'maximum_common_p90_increase_m':b['common_p50_p90_m'][1]-a['common_p50_p90_m'][1],'maximum_rgb_psnr_decrease_db':a['psnr_db']-b['psnr_db'],'maximum_lpips_alex_increase':b['lpips_alex']-a['lpips_alex']}
    thresholds=json.loads((P/'supplement/t3/protocol.json').read_text())['evaluation']['primary_quality_gates_relative_to_t2']
    out={'arms':metrics,'paired':gates,'gates':{key:val>=thresholds[key] if key.startswith('minimum') else val<=thresholds[key] for key,val in gates.items()},'max_delta_from_producer_per_frame':max_delta,'worst_P50_deterioration':max(all_frame,key=lambda f:f['T3']['p50']-f['T2']['p50']),'worst_psnr_deterioration':max(all_frame,key=lambda f:f['T2']['psnr']-f['T3']['psnr']),'per_frame_improved':{field:sum(f['T3'][field]<f['T2'][field] for f in all_frame) for field in ('p50','p90','lpips')}}
    return out,all_frame


def main():
    cv2.setNumThreads(1); torch.set_num_threads(3)
    f=read_csv(F/'frames.csv'); old=read_csv(S/'frames.csv'); c=np.load(F/'survey.npz'); leg=np.load(S/'survey.npz')
    moh=np.loadtxt(RAW/'groundtruth.txt')
    receipt=json.loads((F/'freeze_receipt.json').read_text())
    overlap={q:len({r[q] for r in f}&{r[q] for r in old}) for q in ['rgb','depth']}
    near=1000*np.min(np.abs(np.array([float(r['rgb_s']) for r in f])[:,None]-np.array([float(old[i]['rgb_s']) for i in leg['train']])),axis=1)
    base=json.loads((P/'P0_tum_3dgs/configs/protocol.json').read_text())
    assets=[Path(json.loads((RUN/f't3_eval_001_{m.lower()}/render_receipt.json').read_text())['asset']) for m in M]
    sequences=[np.load(assets[i].parents[0]/'train'/'frame_sequence.npy') for i in [1,2]]
    assert np.array_equal(sequences[0],sequences[1]) and set(sequences[1])==set(leg['train'])
    raw_hash_input=P/'supplement/t3/receipts/evaluated_raw_inputs.sha256'
    hashes={str(p):sha(p) for p in [F/'frames.csv',F/'survey.npz',S/'frames.csv',S/'survey.npz',assets[0],*(path/file for path in assets[1:] for file in ['gaussians.ply','cloud.ply','scene.json','cameras.npz'])]}
    assert all(sha(RAW / r.split(None,1)[1])==r.split(None,1)[0] for r in raw_hash_input.read_text().splitlines())
    for name,sig in receipt['frozen_sha256'].items(): assert hashes[str(F/name)]==sig
    import open3d as o3d
    mesh=o3d.t.geometry.RaycastingScene(nthreads=1)
    mesh.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(assets[0]))))
    lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).cpu().eval()
    per=read_csv(RUN/'t3_eval_001_score/per_frame.csv')
    checks={'old_frames':len(old),'new_frames':len(f),'train':len(leg['train']),'legacy_holdout':len(leg['holdout']),'raw_input_sha256_verified':len(raw_hash_input.read_text().splitlines()),'overlap_between_new_and_all_historical':overlap,'new_train':len(c['train']),'same_training_steps':len(sequences[0]),'pose_max_abs_delta':{q:valid_poses(f,c,q,moh) for q in ['rgb','depth']},'nearest_train_rgb_ms':np.percentile(near,[0,50,100]).tolist(),'asset_and_input_sha256':hashes}
    for name,ledger,cam,paths in [('extra',f,c,[RUN/f't3_eval_001_{arm.lower()}'/'extra' for arm in M]),('legacy',old,leg,[H/'visual_t0_render_001',H/'visual_t2_render_001',RUN/'t3_eval_001_t3/legacy'])]:
        outcome,per_frame=evaluate(ledger,cam,cam['holdout'],paths,[r for r in per if r['split']==name],base['depth_range_m'],lpips,mesh)
        (A/f't3_independent_{name}_frames.json').write_text(json.dumps(per_frame,indent=2)+'\n')
        checks[name]=outcome
        (A/'t3_independent.json').write_text(json.dumps(checks,indent=2)+'\n')
        print(name,outcome['max_delta_from_producer_per_frame'],outcome['paired'],flush=True)


if __name__=='__main__':
    main()
