"""Short Fly2Twin run on frozen external cameras, optical depth and fresh fused points."""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.gaussian.render import render
from recon.gaussian.train import train
from recon.geometry.transforms import normalization, resize_K
from recon.io.common import dump
from recon.io.export import export_scene
from recon.io.ply import read_ply


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def views_from(root):
    records = json.loads((root / 'input/views.json').read_text())
    if isinstance(records, dict):
        records = records['views']
    if len({int(row['id']) for row in records}) != len(records):
        raise ValueError('Duplicate view ID')
    return records


def inputs(root, records, width, arm, seed_cap, fixed_normalization=None):
    poses = np.array([r['c2w'] for r in records], dtype=np.float64)
    native_k = np.array([r['K'] for r in records], dtype=np.float64)
    if root.parent.name == 'counter':
        # Counter stores original COLMAP intrinsics with pixel centers at (i+.5,j+.5).
        native_k[:, :2, 2] -= .5
    ids = np.array([int(r['id']) for r in records])
    train_indices = np.array([i for i, r in enumerate(records) if r['split'] == 'train'])
    test_indices = np.array([i for i, r in enumerate(records) if r['split'] == 'test'])
    sw, sh = int(records[0]['width']), int(records[0]['height'])
    assert all((int(r['width']),int(r['height'])) == (sw, sh) for r in records)
    height = round(width * sh / sw)
    center, radius, scale = normalization(poses[train_indices], np.arange(len(train_indices)), fixed=fixed_normalization)
    normalized = poses.copy()
    normalized[:, :3, 3] = (normalized[:, :3, 3] - center) / radius
    # Public manifest K is in image-index convention. gsplat samples pixel centres at (i+.5,j+.5).
    intrinsics = resize_K(native_k, width, height, sw, sh)
    intrinsics[:, :2, 2] += .5
    geometry = root / 'geometry' / arm / 'initial.npz'
    with np.load(geometry) as init:
        points, colors = init['points'], init['colors']
    if colors.dtype.kind in 'ui' or colors.max() > 1.01:
        colors = colors.astype(np.float32) / 255
    picked = np.random.default_rng(42).choice(len(points), min(seed_cap,len(points)), replace=False)
    data = dict(points=((points[picked]-center)/radius).astype(np.float32),
                colors=colors[picked].astype(np.float32), scene_scale=scale,
                center=center.tolist(), meters_per_unit=radius, group='reproduction',
                camera_group='fixed external SfM', width=width, height=height,
                arbitrary_scale=True, train_indices=train_indices, test_indices=test_indices,
                c2w=torch.tensor(normalized, dtype=torch.float32, device='cuda'),
                c2w_m=poses, K=torch.tensor(intrinsics,dtype=torch.float32,device='cuda'),
                K_native=native_k, frame_ids=ids, timestamp_ns=np.array(
                    [int(r.get('timestamp_ns') or r.get('record_ns') or 0) for r in records],dtype=np.int64),
                manifest={'resolution':[sw, sh]}, image_cache_frames=128,
                depth_source='historical PGSR optical camera-z; no metric scale')
    by_id = {int(r['id']):r for r in records}

    @lru_cache(maxsize=128)
    def image(frame,w,h):
        im = cv2.imread(str(by_id[frame]['image']))
        if im is None:
            raise FileNotFoundError(by_id[frame]['image'])
        return cv2.cvtColor(cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)

    @lru_cache(maxsize=32)
    def domain(index,w,h):
        path = records[index].get('mask')
        if not path:
            return np.ones((h,w),bool)
        mask = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        return cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)>0

    @lru_cache(maxsize=128)
    def external_prior(index,w,h):
        row = records[index]
        path = row.get('depth') or row.get('depth_path')
        if not path:
            return np.zeros((h,w),np.float32),np.zeros((h,w),bool)
        with np.load(path,allow_pickle=False) as z:
            d = np.asarray(z['camera_z'] if 'camera_z' in z else z['depth_z']).squeeze().astype(np.float32)
            alpha = np.asarray(z['alpha']).squeeze()
            mask = np.isfinite(d) & (d>0) & np.isfinite(alpha) & (alpha>=.5)
            for key in ('valid','image_domain_mask'):
                if key in z:
                    mask &= z[key].squeeze().astype(bool)
        d[~mask]=0
        d *= float(row.get('depth_to_world_scale',1.))
        return (cv2.resize(d,(w,h),interpolation=cv2.INTER_NEAREST),
                cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool) & domain(index,w,h))

    data['external_prior']=external_prior
    if any(r.get('mask') for r in records):
        data['image_mask']=domain
    return data,image,domain,geometry


def load_export(path,center,radius):
    v=read_ply(path)
    def columns(names):
        return np.stack([v[n] for n in names],axis=-1).astype(np.float32)
    fixed={
        'means':((columns('xyz')-np.asarray(center))/radius).astype(np.float32),
        'scales':columns([f'scale_{i}' for i in range(3)])-np.log(np.float32(radius)),
        'quats':columns([f'rot_{i}' for i in range(4)]),
        'opacities':np.array(v['opacity'],dtype=np.float32),
        'sh0':columns([f'f_dc_{i}' for i in range(3)])[:,None,:],
        'shN':columns([f'f_rest_{i}' for i in range(45)]).reshape(-1,3,15).transpose(0,2,1)}
    return {k:torch.from_numpy(x.copy()).cuda() for k,x in fixed.items()}


def score(pred,target,valid):
    mse=((pred-target)**2)[valid].mean()
    def smooth(a):
        return cv2.GaussianBlur(a,(11,11),1.5,borderType=cv2.BORDER_REFLECT)
    mx,my=smooth(pred),smooth(target)
    vx,vy=smooth(pred*pred)-mx*mx,smooth(target*target)-my*my
    cov=smooth(pred*target)-mx*my
    ssim=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    centers=cv2.erode(valid.astype(np.uint8),np.ones((11,11),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    return float(-10*np.log10(max(mse,1e-12))),float(ssim[centers].mean()),int(centers.sum())


@torch.no_grad()
def evaluate(root, data, image, domain, records):
    path=root/'export/gaussians.ply'
    model=load_export(path,data['center'],data['meters_per_unit'])
    dest=root/'evaluation'
    for name in ('render','pairs'):
        (dest/name).mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in data['test_indices']:
        rec=records[i];fid=int(rec['id']); w,h=data['width'],data['height']
        rgb,_,_=render(model,data['c2w'][i:i+1],data['K'][i:i+1],w,h)
        pred=rgb[0,:,:,:3].clamp(0,1).cpu().numpy()
        target=image(fid,w,h); valid=domain(i,w,h)
        psnr,ssim,centers=score(pred,target.astype(np.float32)/255,valid)
        gen=np.rint(pred*255).astype(np.uint8)
        err=np.mean(np.abs(target.astype(float)-gen),axis=2)
        heat=cv2.applyColorMap(np.uint8(np.minimum(err*3,255)),cv2.COLORMAP_INFERNO)
        heat[~valid]=0
        png=dest/'render'/f'{fid}.png'; pair=dest/'pairs'/f'{fid}.jpg'
        assert cv2.imwrite(str(png),cv2.cvtColor(gen,cv2.COLOR_RGB2BGR))
        panel=np.hstack((cv2.cvtColor(target,cv2.COLOR_RGB2BGR),cv2.cvtColor(gen,cv2.COLOR_RGB2BGR),heat))
        assert cv2.imwrite(str(pair),panel)
        rows.append(dict(id=fid,name=rec['name'],psnr=psnr,ssim=ssim,valid_pixels=int(valid.sum()),
                         eval_pixels=w*h,ssim_centers=centers,pair_path=str(pair.relative_to(root))))
    with (dest/'per_view.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    dump(dest/'summary.json',dict(views=len(rows),resolution=[w,h],fixed_cameras=True,
        rendered_from='export/gaussians.ply',ply_sha256=sha256(path),model_points=len(model['means']),
        mean_psnr=float(np.mean([r['psnr'] for r in rows])),mean_ssim=float(np.mean([r['ssim'] for r in rows])),
        worst=min(rows,key=lambda r:r['psnr']),best=max(rows,key=lambda r:r['psnr']),
        aggregation='per-view arithmetic mean; file RGB/255; PSNR within mask; SSIM11x11 sigma1.5 valid centers'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('--width',type=int,default=512)
    parser.add_argument('--steps',type=int,default=2000);parser.add_argument('--seed-cap',type=int,default=40000)
    parser.add_argument('--arm',choices=('off','on'),default='off')
    parser.add_argument('--normalization-from', type=Path,
                        help='Reuse the coordinate normalization from a frozen training configuration')
    parser.add_argument('--eval-only',action='store_true')
    args=parser.parse_args();root=args.root.resolve(); records=views_from(root)
    cv2.setNumThreads(1);torch.set_num_threads(3)
    checkpoint = root / 'train/final.pt'
    if checkpoint.exists() and not args.eval_only:
        raise FileExistsError('Training checkpoint already exists. Use --eval-only.')
    baseline = args.normalization_from
    if args.eval_only:
        saved = json.loads((root / 'train/run_identity.json').read_text())
        if args.arm != saved['arm'] or args.width != saved['resolution'][0]:
            raise ValueError('Evaluation arm and width must match the frozen training run')
        baseline = root / 'train/config.json'
    fixed = json.loads(baseline.read_text()) if baseline else None
    data,image,domain,geometry=inputs(root,records,args.width,args.arm,args.seed_cap,fixed)
    for name in ('train','export','fuse'):
        (root/name).mkdir(exist_ok=True)
    fused=root/'fuse/initial.npz'
    with np.load(geometry,allow_pickle=False) as source:
        colors = source['colors']
        if colors.dtype.kind in 'ui' or colors.max() > 1.01:
            colors = colors.astype(np.float32) / 255
        np.savez(fused, points=source['points'], colors=colors)
    if not args.eval_only:
        dump(root/'train/run_identity.json',dict(input_sha256=sha256(root/'input/views.json'),
            geometry_sha256=sha256(geometry),arm=args.arm,seed_cap=args.seed_cap,
            actual_seeds=len(data['points']),steps=args.steps,resolution=[data['width'],data['height']],
            source_sha256={str(p):sha256(p) for p in (Path(__file__),Path(__file__).resolve().parents[2]/'recon/gaussian/train.py')},
            normalization_scope='fixed baseline training camera poses' if baseline else 'training camera poses only',
            normalization_reference=dict(path=str(baseline.resolve()), sha256=sha256(baseline)) if baseline else None,
            pose_note='historical SfM, fixed; timestamp 0 when unavailable'))
        settings=dict(steps=args.steps,seed=42,scale_densification=True,depth_lambda=.1,aniso_lambda=.1)
        train(data,root/'train',None,image,settings)
    export_scene(root,root/'export',data,name=root.parent.name,subtitle='Fly2Twin · 固定相机短训')
    evaluate(root,data,image,domain,records)

if __name__=='__main__':
    main()
