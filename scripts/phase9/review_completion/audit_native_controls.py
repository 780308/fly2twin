"""Verify the native-surface fallback and native Gaussian positive/negative controls."""
from collections import defaultdict
from pathlib import Path
import json
import os

import cv2
import numpy as np
import open3d as o3d

from audit_motion import A,B,H,W,j,jl,csvs,hd,run_stats,native


def png(p):
    return cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)


def colors():
    t0=B/'native_t0_film_001'; t3=B/'native_t3_surface_film_001'; base=W/'phase2_20261201/m6_public_rgbd_01'; surveys=csvs(base/'survey/frames.csv'); shots=j(B/'native_t0_package_002/survey_film.json')['shots'];
    photo={}
    mesh=o3d.io.read_triangle_mesh(str(base/'survey/registered_rgbd_tsdf.ply')); t=np.asarray(mesh.triangles); v=np.asarray(mesh.vertices); src=np.asarray(mesh.vertex_colors); expected=baked=np.load(B/'native_t3_surface_001/surface.npz'); assert np.array_equal(v.astype('f4'),baked['positions']);
    lin=np.where(src<=.04045,src/12.92,((src+.055)/1.055)**2.4).astype('f4'); modified=np.any(np.abs(lin-baked['linear'])>1e-6,axis=1);
    caster=o3d.t.geometry.RaycastingScene(nthreads=2); caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh)); in_view={};
    for shot in shots:
        n=shot['survey_frame']; assert surveys[n]['training']=='True'; photo[n]=png(base/'input/rgbd_dataset_freiburg1_room'/surveys[n]['rgb']); K=np.asarray(shot['intrinsic']); pose=np.asarray(shot['pose_camera_to_world_optical']); y,x=np.indices(photo[n].shape[:2]);
        rays=np.stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)),axis=-1)@pose[:3,:3].T; query=np.concatenate((np.broadcast_to(pose[:3,3],rays.shape),rays),axis=-1);
        first=caster.cast_rays(o3d.core.Tensor(query.astype('f4')),nthreads=2); present=np.isfinite(first['t_hit'].numpy()); mask=np.zeros(present.shape,dtype=bool); mask[present]=modified[t[first['primitive_ids'].numpy()[present]]].any(axis=1); in_view[n]=mask
    res=defaultdict(list)
    def psnr(im,gt):
        d=im.astype('i2')-gt.astype('i2'); return -10*np.log10(np.square(d.astype('f4')).mean()/255**2)
    for r,s in zip(jl(t0/'native_frames.jsonl'),jl(t3/'native_frames.jsonl'),strict=True):
        nr,ns=(f['render'] for f in (r,s)); c=nr['survey_frame']; assert c==ns['survey_frame'] and r['tick']==s['tick']; assert nr['hydra_view_matrix']==ns['hydra_view_matrix'] and nr['hydra_projection_matrix']==ns['hydra_projection_matrix']
        z0=png(t0/nr['file']); z3=png(t3/ns['file']); per=np.max(np.abs(z0.astype('i2')-z3.astype('i2')),axis=-1); mask=in_view[c];
        res[c].append([psnr(z0,photo[c]),psnr(z3,photo[c]),int(mask.sum()),(per[mask]>12).mean(),(per[~mask]>12).mean()])
    return {'changed_vertices_by_rgb':int(modified.sum()),'total_vertices':len(v),'metrics':{str(c):{'native_film_frames':len(run),**dict(zip(['t0_full_frame_mean_PSNR_dB','surface_full_frame_mean_PSNR_dB','projected_first_hit_pixels','change_fraction_over_12_projected','change_fraction_over_12_outside'],np.mean(run,axis=0).tolist()))} for c,run in res.items()}}


def probe(root):
    control={key:png(root/(key+'.png')) for key in ('cube_center','cube_shifted','gaussian_hidden','gaussian_visible')}
    metrics={}
    for t0,t1 in [('cube_center','cube_shifted'),('gaussian_hidden','gaussian_visible')]:
        a,b=control[t0],control[t1]; diff=np.max(np.abs(a.astype('i2')-b.astype('i2')),axis=-1); metrics[t0+'__'+t1]={'pixels':diff.size,'changed_fraction_any':float((diff>0).mean()),'changed_fraction_gt_8':float((diff>8).mean()),'changed_fraction_gt_12':float((diff>12).mean()),'changed_fraction_gt_20':float((diff>20).mean()),'sha256':[hd(root/(name+'.png')) for name in (t0,t1)],'std':[float(a.std()),float(b.std())]}
    return metrics


if __name__=='__main__':
    phys,rows=run_stats(B/'native_t3_surface_film_001','tum'); ref,_,=run_stats(H/'eng_t0_physx_001','tum'); assert phys['hashes']==ref['hashes'];
    native_receipt=native(B/'native_t3_surface_film_001','tum',rows,B/'native_t3_surface_media_001/tum_t3_surface_native_physx.mp4',5);
    receipt={'t3_surface_native':native_receipt,'identical_T0_PhysX_telemetry_files':phys['hashes'],'appearance_against_original_training_photos':colors(),'Isaac6_006':probe(B/'native_probe_006')}
    (A/'native_controls_independent.json').write_text(json.dumps(receipt,indent=2)+'\n')
