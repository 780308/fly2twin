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


def verify_depth_inputs(prepared, appearance, windows):
    """Compare IDs in the saved tensors, data selection and optimizer visit counters."""
    selection = load(prepared/'selection.json')
    identity = load(appearance/'train/identity.json')
    train = set(selection['train_frame_ids'])
    dev = set(selection['holdout_frame_ids'])
    if train & dev or train != set(identity['train_ids']) or dev != set(identity['dev_ids']):
        raise ValueError('Prepared and optimized frame identities differ')
    with np.load(appearance/'train/train_visits.npz') as visits:
        if set(visits['frame_ids']) != train or (visits['visits'] <= 0).any():
            raise ValueError('Actual optimizer visits differ from the prepared training set')
        updates = int(visits['visits'].sum())
        visit_range = [int(visits['visits'].min()), int(visits['visits'].max())]
    if updates != identity['schedule']['steps']:
        raise ValueError('Actual update count differs from the frozen schedule')
    observed, windows_seen = set(), []
    for path in sorted(windows.glob('K*/prediction.npz')):
        with np.load(path) as prediction:
            ids = prediction['frame_ids'].tolist()
        if ids != load(path.parent/'report.json')['frame_ids']:
            raise ValueError(f'Window frame names differ from tensor IDs in {path}')
        observed.update(ids)
        windows_seen.append(ids)
    if observed != train:
        raise ValueError('VGGT window union differs from the training set')
    units = load(prepared/'source_to_work.json')
    rec = pycolmap.Reconstruction(units['source_model'])
    by_id = {int(Path(im.name).stem): im for im in rec.images.values() if im.has_pose}
    chunks = []
    with np.load(prepared/'cameras.npz') as cameras:
        points, point_ids = cameras['points'], cameras['source_point_ids']
        for frame_id, pose in zip(cameras['frame_ids'], cameras['c2w']):
            if frame_id in train:
                obs_ids = [obs.point3D_id for obs in by_id[frame_id].get_observation_points2D()]
                indices = np.searchsorted(point_ids, np.asarray(obs_ids, dtype=np.uint64))
                z = (points[indices] - pose[:3,3]) @ pose[:3,2]
                chunks.append(z[z > 0])
    z = np.concatenate(chunks)
    median_z = float(np.median(z))
    if len(z) != units['positive_training_observations'] or abs(median_z - 2.0) > 1e-6:
        raise ValueError('Recomputed training observation depths differ from the prepared scale')
    return dict(positive_train_work_depths=len(z), median_train_work_depth=median_z,
                weight_sha256=load(windows/'windows.json')['weight_sha256'],
                window_count=len(windows_seen), window_lengths=[len(ids) for ids in windows_seen],
                unique_window_ids=len(observed), development_ids_in_windows=sorted(dev & observed),
                development_count=len(dev), updates=updates, visits_min_max=visit_range)


def audit(prepared,out,appearance,stage='final',perceptual=None):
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
        ev=appearance/'evaluation'/stage
        train_identity=load(appearance/'train/identity.json')
        train_ids,dev_ids=set(train_identity['train_ids']),set(train_identity['dev_ids'])
        if train_ids & dev_ids or dev_ids!=set(ids[sp['test_indices']]):raise ValueError('Training and development identities mismatch')
        src={r['frame_id']:Path(r['path']) for r in m['frames']}
        rows=list(csv.DictReader((ev/'views.csv').open()))
        if perceptual is not None:
            import torch
            with (ev/'lpips.csv').open() as stream:
                scores={int(r['frame_id']):float(r['lpips_alex']) for r in csv.DictReader(stream)}
            if set(scores)!=dev_ids: raise ValueError('LPIPS denominator differs from frozen development IDs')
        errors=[]; ssim_errors=[]; center_denominators=[]; recomputed=[]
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
            recomputed.append(dict(frame_id=fid,png_psnr_db=psnr,png_ssim=png_ssim,
                                   reported_psnr_db=float(row['psnr']),reported_ssim=float(row['ssim']),
                                   valid_pixels=w*h,ssim_centers=(w-10)*(h-10)))
            if perceptual is not None:
                # RGB [-1,+1] on CPU versus the delivery scorer's normalize=True GPU call.
                def lpips_image(im):
                    rgb = torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).permute(2,0,1)
                    return (rgb.float().unsqueeze(0)/255)*2-1
                with torch.inference_mode():
                    value=float(perceptual(lpips_image(truth),lpips_image(pred)))
                perceptual.reset()
                recomputed[-1].update(cpu_lpips=value,reported_lpips=scores[fid])
        if set(int(r['frame_id']) for r in rows)!=dev_ids or len(rows)!=len(dev_ids) or not all(center_denominators):
            raise ValueError('Incomplete evaluation denominator')
        if max(errors)>.15 or max(ssim_errors)>.003:
            raise ValueError('Recomputed PNG versus float metrics exceed 0.15 dB PSNR or 0.003 SSIM')
        with (out/'recomputed_views.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=recomputed[0])
            writer.writeheader()
            writer.writerows(recomputed)
        result.update(appearance=str(appearance),stage=stage,checked_png_views=len(rows),max_png_vs_float_psnr_db=max(errors),
                      max_png_vs_float_ssim=max(ssim_errors),all_valid_pixel_and_ssim_center_denominators_checked=True)
        if perceptual is not None:
            result['max_cpu_vs_reported_lpips']=max(abs(r['cpu_lpips']-r['reported_lpips']) for r in recomputed)
            if result['max_cpu_vs_reported_lpips']>1e-4: raise ValueError('CPU AlexNet LPIPS differs from delivered scores')
    (out/'independent_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prepared',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--appearance',type=Path)
    p.add_argument('--verify-windows',type=Path,help='check saved VGGT window IDs and optimizer visits only')
    p.add_argument('--stage',default='final',choices=['step-2000','step-4000','final','ply'])
    p.add_argument('--all-stages',action='store_true')
    p.add_argument('--lpips',action='store_true',help='independently score all selected PNGs using CPU AlexNet LPIPS')
    a=p.parse_args()
    if a.verify_windows:
        if not a.appearance:
            p.error('--verify-windows requires --appearance')
        protocol = verify_depth_inputs(a.prepared,a.appearance,a.verify_windows)
        a.out.mkdir(parents=True,exist_ok=True)
        (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        raise SystemExit(0)
    perceptual=None
    if a.lpips:
        import torch
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        torch.set_num_threads(2)
        perceptual=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=False).cpu().eval()
    if a.all_stages:
        for label in ('step-2000','step-4000','final','ply'):
            audit(a.prepared,a.out/label,a.appearance,label,perceptual)
    else:
        audit(a.prepared,a.out,a.appearance,a.stage,perceptual)
