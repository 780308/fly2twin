"""Independently inspect prepared Truck cameras and recompute fixed-view PNG metrics."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pycolmap
from scipy.ndimage import convolve1d


def load(p):
    return json.loads(p.read_text())


def ssim_on_valid_centers(a,b):
    # Independently reconstruct the 11-tap, sigma=1.5 separable Gaussian; discard
    # the five-pixel border on all sides so padding cannot affect the result.
    kernel=np.exp(-np.square(np.arange(-5,6,dtype=float))/(2*1.5**2))
    kernel/=kernel.sum()
    def smooth(x):
        return convolve1d(convolve1d(x,kernel,axis=0),kernel,axis=1)
    ma, mb = smooth(a), smooth(b)
    var_a, var_b = smooth(a*a)-ma*ma, smooth(b*b)-mb*mb
    cross = smooth(a*b)-ma*mb
    score=(2*ma*mb+1e-4)*(2*cross+9e-4)/((ma*ma+mb*mb+1e-4)*(var_a+var_b+9e-4))
    return float(score[5:-5,5:-5].mean())


def camera_plot(path, cameras, points, colors, dev):
    centers = cameras[:, :3, 3]
    origin = np.median(centers,axis=0)
    _, _, axes = np.linalg.svd(centers-origin,full_matrices=False)
    camera_xy = (centers-origin) @ axes[:2].T
    lo, hi = np.min(camera_xy,axis=0),np.max(camera_xy,axis=0)
    scale = 700 / max(hi-lo)
    def screen(x):
        xy=(x-origin) @ axes[:2].T
        return np.rint((xy-(lo+hi)/2)*[scale,-scale]+[435,415]).astype(int)
    image=Image.new('RGB',(870,855),(20,25,31))
    draw=ImageDraw.Draw(image)
    subset=np.random.default_rng(7).choice(len(points),min(55000,len(points)),replace=False)
    for p,c in zip(screen(points[subset]),colors[subset]):
        if np.all((p>=0)&(p<[870,805])):
            draw.point(tuple(p), tuple(np.rint(np.clip(c,0,1)*200).astype(int)))
    coords=screen(centers)
    draw.line([tuple(p) for p in coords],fill='#75cce2',width=1)
    for i in np.arange(0,len(cameras),max(1,len(cameras)//36)):
        c=cameras[i]
        # Ground-plane projection of a camera viewing cone in camera x/z.
        cone=np.array([[-.07,0,.18],[.07,0,.18]]) @ c[:3,:3].T +c[:3,3]
        a,b=[tuple(p) for p in screen(cone)];q=tuple(coords[i])
        draw.line([q,a,b,q],fill='#ffe098',width=2)
    for i in dev:
        x,y=coords[i]
        draw.ellipse((x-3,y-3,x+3,y+3),fill='#f58261')
    for i,label in ((0,'first'),(-1,'last')):
        x,y=coords[i];draw.text((x+4,y+4),label,fill='white')
    draw.rectangle((0,808,870,855),fill=(20,25,31))
    draw.text((14,817),'Camera-centre PCA plane | cyan: sequence | orange: dev | yellow: optical frusta | RGB: observed sparse points',fill='white')
    draw.text((14,836),'Viewport follows the camera path. Peripheral sparse points outside it are clipped for display only.',fill='#bbcad4')
    image.save(path)


def audit(prepared,out,appearance):
    out.mkdir(parents=True,exist_ok=True)
    m=load(prepared/'manifest.json');sp=load(prepared/'selection.json');units=load(prepared/'source_to_work.json')
    rec=pycolmap.Reconstruction(units['source_model'])
    centers=[]; reproj=[]; z_diff=[]; checks=[]
    ids=np.array([r['frame_id'] for r in m['frames']])
    with np.load(prepared/'cameras.npz') as c:
        if not np.array_equal(ids,c['frame_ids']):raise ValueError('Manifest/NPZ ID disagreement')
        by_frame={int(Path(im.name).stem):im for im in rec.images.values() if im.has_pose}
        if set(ids)!=set(by_frame) or set(sp['test_indices'])!=set(range(7,len(ids),8)):
            raise ValueError('Original registration/split mismatch')
        pose,K=c['c2w'],c['K']
        points,point_ids,colors=c['points'],c['source_point_ids'],c['colors']
        for i in np.linspace(0,len(ids)-1,11).round().astype(int):
            im=by_frame[int(ids[i])]; native=im.cam_from_world().matrix()
            C=-native[:,:3].T @ native[:,3]
            mapped=units['scale']*(C-units['center'])
            centers.append(np.linalg.norm(mapped-pose[i,:3,3]))
            obs=im.get_observation_points2D()
            take=np.linspace(0,len(obs)-1,min(80,len(obs))).astype(int)
            pids=np.array([obs[j].point3D_id for j in take],dtype=np.uint64)
            ix=np.searchsorted(point_ids,pids)
            if not np.array_equal(point_ids[ix],pids):raise ValueError('Missing point')
            xyz=(points[ix]-pose[i,:3,3]) @ pose[i,:3,:3]
            pred=xyz@K[i].T;pred=pred[:,:2]/pred[:,2:3]
            pcam=np.asarray([native[:,:3]@rec.points3D[int(k)].xyz + native[:,3] for k in pids])
            source_uv=im.camera.img_from_cam(pcam)
            factor=np.asarray(m['resolution'])/[im.camera.width,im.camera.height]
            obs_uv=np.array([obs[j].xy for j in take])*factor-.5
            checks.extend(np.linalg.norm(pred-(source_uv*factor-.5),axis=1))
            reproj.extend(np.linalg.norm(pred-obs_uv,axis=1))
            z_diff.extend(np.abs(xyz[:,2]-units['scale']*pcam[:,2]))
        camera_plot(out/'trajectory.jpg',pose,points,colors,sp['test_indices'])
    result=dict(frames=len(ids),train_count=len(sp['train_indices']),dev_count=len(sp['test_indices']),
                checked_images=len(centers),checked_observations=len(reproj),
                max_center_transform_error=max(centers),max_optical_z_transform_difference=max(z_diff),
                max_projection_difference_px=max(checks),observation_reprojection_px_p50_p90=np.percentile(reproj,[50,90]).tolist(),
                full_train_work_z_median=units['work_camera_z']['p50'])
    if max(checks)>.03 or abs(result['full_train_work_z_median']-2)>1e-6:raise ValueError(result)
    if appearance:
        ev=appearance/'evaluation'/'final'
        train_identity=load(appearance/'train/identity.json')
        train_ids,dev_ids=set(train_identity['train_ids']),set(train_identity['dev_ids'])
        if train_ids & dev_ids or dev_ids!=set(ids[sp['test_indices']]):raise ValueError('Training and development identities mismatch')
        src={r['frame_id']:Path(r['path']) for r in m['frames']}
        rows=list(csv.DictReader((ev/'views.csv').open()))
        errors=[]; ssim_errors=[]; center_denominators=[]
        for row in rows:
            fid=int(row['frame_id'])
            pred=cv2.imread(str(ev/f'{fid}.png'))
            h,w=pred.shape[:2]
            truth=cv2.resize(cv2.imread(str(src[fid])),(w,h),interpolation=cv2.INTER_AREA)
            mse=np.square((truth.astype('f8')-pred)/255).mean()
            psnr=-10*np.log10(max(mse,1e-12))
            errors.append(abs(psnr-float(row['psnr'])))
            png_ssim=ssim_on_valid_centers(truth.astype('f4')/255,pred.astype('f4')/255)
            ssim_errors.append(abs(png_ssim-float(row['ssim'])))
            center_denominators.append(int(row['ssim_centers'])==(h-10)*(w-10) and int(row['valid_pixels'])==w*h)
        if set(int(r['frame_id']) for r in rows)!=dev_ids or len(rows)!=len(dev_ids) or not all(center_denominators):
            raise ValueError('Incomplete evaluation denominator')
        if max(errors)>.15 or max(ssim_errors)>.003:
            raise ValueError('Recomputed PNG versus float metrics exceed 0.15 dB PSNR or 0.003 SSIM')
        result.update(appearance=str(appearance),checked_png_views=len(rows),max_png_vs_float_psnr_db=max(errors),
                      max_png_vs_float_ssim=max(ssim_errors),all_valid_pixel_and_ssim_center_denominators_checked=True)
    (out/'independent_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prepared',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--appearance',type=Path)
    a=p.parse_args()
    audit(a.prepared,a.out,a.appearance)
