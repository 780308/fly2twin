"""Train a frozen Truck split, export the full SH model and independently evaluate it."""
import argparse
import csv
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from recon.gaussian.train import train, memory_stats
from recon.gaussian.schedule import schedule
from recon.gaussian.render import render
from recon.geometry.transforms import normalization, resize_K
from recon.io.common import digest, dump
from recon.io.export import export_scene
from scripts.truck.display_metadata import update as display_metadata
from scripts.reproduction.fit_scene import score, load_export


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs(prepared, fuse, width, cap, pilot=False, *, initial_path=None, nested_sampling_seed=None):
    verified = read(fuse/'report.json')
    for key,wanted in verified['input_identity'].items():
        if digest(prepared/key)!=wanted:
            raise ValueError(f'Fusion camera/image manifest has changed: {key}')
    manifest = read(prepared / 'manifest.json')
    split = read(prepared / 'selection.json')
    frames = manifest['frames']
    ids = np.array([r['frame_id'] for r in frames], dtype=np.int64)
    with np.load(prepared / 'cameras.npz') as camera:
        assert np.array_equal(camera['frame_ids'], ids)
        K, poses = camera['K'], camera['c2w']
    train_ix = np.array(split['train_indices'], dtype=int)
    dev_ix = np.array(split['test_indices'], dtype=int)
    assert np.array_equal(ids[train_ix], split['train_frame_ids'])
    assert not set(train_ix) & set(dev_ix)
    if 'test_frame_ids' in split:
        assert np.array_equal(ids[dev_ix], split['test_frame_ids'])
    native_w, native_h = manifest['resolution']
    height = round(native_h * width / native_w)
    cache = fuse / 'cache'
    depths = np.load(cache / 'depth_m.npy', mmap_mode='r')
    good = np.load(cache / 'good.npy', mmap_mode='r')
    with np.load(cache / 'frames.npz') as z:
        slots = {int(fid): i for i, fid in enumerate(z['frame_ids'])}
    if any(np.any(good[slots[f]]) for f in ids[dev_ix] if f in slots):
        raise ValueError('Development geometry present in training cache')
    eligible = [i for i in train_ix if ids[i] in slots and np.any(good[slots[ids[i]]])]
    if pilot:
        train_ix = np.array(eligible)
    elif len(eligible) != len(train_ix):
        raise ValueError(f'Only {len(eligible)} of {len(train_ix)} training priors have support')
    if not len(train_ix):
        raise ValueError('Empty training set')
    center, radius, scale = normalization(poses[train_ix], np.arange(len(train_ix)))
    normalized = poses.copy()
    normalized[:, :3, 3] = (poses[:, :3, 3] - center) / radius
    intrinsics = resize_K(K, width, height, native_w, native_h)
    intrinsics[:, :2, 2] += .5
    with np.load(initial_path or fuse / 'initial.npz', allow_pickle=False) as z:
        points, colors = z['points'], z['colors']
    if colors.dtype.kind in 'ui' or colors.max() > 1.01:
        colors = colors.astype(np.float32)/255
    count = min(cap, len(points))
    if nested_sampling_seed is None:
        indices = np.random.default_rng(42).choice(len(points), count, replace=False)
    else:
        indices = np.random.default_rng(nested_sampling_seed).permutation(len(points))[:count]
    paths = {int(row['frame_id']):(prepared / row['path']).resolve() for row in frames}
    masks = {int(row['frame_id']):(prepared / row['mask']).resolve() for row in frames if 'mask' in row}
    if masks and len(masks) != len(frames):
        raise ValueError('A masked image dataset must supply one domain mask per frame')

    @lru_cache(maxsize=96)
    def image(fid,w,h):
        src = cv2.imread(str(paths[int(fid)]))
        if src is None:
            raise FileNotFoundError(paths[int(fid)])
        return cv2.cvtColor(cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)

    @lru_cache(maxsize=8)
    def domain(index,w,h):
        path = masks[int(ids[index])]
        im = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(path)
        return cv2.resize(im,(w,h),interpolation=cv2.INTER_NEAREST)>0

    @lru_cache(maxsize=32)
    def prior(index,w,h):
        slot=slots[ids[index]]
        depth=cv2.resize(np.asarray(depths[slot]),(w,h),interpolation=cv2.INTER_NEAREST)
        mask=cv2.resize(good[slot].astype('u1'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
        mask &= np.isfinite(depth) & (depth>0)
        if masks:
            mask &= domain(index,w,h)
        return depth,mask

    group = 'S20' if prepared.name == 'F' else 'Truck'
    data=dict(group=group,camera_group=prepared.name,width=width,height=height,center=center.tolist(),
              meters_per_unit=radius,scene_scale=scale,train_indices=train_ix,test_indices=dev_ix,
              points=((points[indices]-center)/radius).astype(np.float32),colors=colors[indices].astype(np.float32),
              c2w=torch.tensor(normalized,dtype=torch.float32,device='cuda'),c2w_m=poses,
              K=torch.tensor(intrinsics,dtype=torch.float32,device='cuda'),K_native=K,
              frame_ids=ids,timestamp_ns=np.array([r['timestamp_ns'] for r in frames],np.int64),
              manifest=manifest,arbitrary_scale=True,external_prior=prior,image_cache_frames=96)
    if masks:
        data['image_mask']=domain
    return data,image,points,colors,indices


def checkpoints(out, requested, interval):
    rows=[]
    def record(step, splats, plan, loss, rgb, depth, aniso, start):
        if step in requested:
            dst=out/f'step-{step}.pt'
            temp=dst.with_suffix('.partial')
            torch.save(dict(step=step,degree=min((step-1)//plan['sh_interval'],3),
                            splats={key:v.detach().cpu() for key,v in splats.items()}),temp)
            temp.replace(dst)
        if step == 1 or step % interval == 0 or step==plan['steps']:
            torch.cuda.synchronize()
            rows.append(dict(step=step,seconds=time.perf_counter()-start,loss=float(loss.detach()),
                             rgb=float(rgb.detach()),inverse_depth=float(depth.detach()),anisotropy=float(aniso.detach()),
                             gaussians=len(splats['means']),**memory_stats()))
            table(out/'curve.csv',rows)
    return record


@torch.inference_mode()
def evaluate(run, data, image, model, label, degree, reference=None, perceptual=None):
    dest=run/'evaluation'/label
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    w,h=data['width'],data['height']
    valid=np.ones((h,w),bool)
    for i in data['test_indices']:
        fid=int(data['frame_ids'][i])
        if 'image_mask' in data:
            valid=data['image_mask'](i,w,h)
        c,K=data['c2w'][i:i+1],data['K'][i:i+1]
        pred,alpha,_=render(model,c,K,w,h,degree=degree)
        rgb=pred[0].clamp(0,1).cpu().numpy()
        target=image(fid,w,h)
        psnr,ssim,n=score(rgb,target.astype('f4')/255,valid)
        png=np.rint(rgb*255).astype('u1')
        row=dict(frame_id=fid,psnr=psnr,ssim=ssim,valid_pixels=int(valid.sum()),ssim_centers=n,
                 alpha_above_half=float((alpha[0,:,:,0].cpu().numpy()[valid]>.5).mean()))
        if perceptual is not None:
            gt=torch.from_numpy(target.copy()).to(pred.device).float().permute(2,0,1)[None]/255
            row['lpips_alex']=float(perceptual(pred.clamp(0,1).permute(0,3,1,2),gt))
            perceptual.reset()
        if reference is not None:
            orig=cv2.imread(str(reference/f'{fid}.png'))
            if orig is None: raise FileNotFoundError(reference/f'{fid}.png')
            err=np.abs(orig.astype('i2')-png[...,::-1].astype('i2'))
            row.update(reload_max_channel=int(err.max()),reload_mean_channel=float(err.mean()))
        if not cv2.imwrite(str(dest/f'{fid}.png'),png[...,::-1]):
            raise IOError(dest)
        heat=cv2.applyColorMap(np.minimum(np.abs(target.astype('f4')-png).mean(-1)*4,255).astype('u1'),cv2.COLORMAP_INFERNO)
        heat[~valid]=0
        cv2.imwrite(str(dest/f'{fid}-pair.jpg'),np.hstack((target[...,::-1],png[...,::-1],heat)))
        rows.append(row)
    table(dest/'views.csv',rows)
    ordered=sorted(rows,key=lambda x:x['psnr'])
    stats={k:dict(mean=float(np.mean([r[k] for r in rows])),median=float(np.median([r[k] for r in rows])))
           for k in ['psnr','ssim','alpha_above_half','lpips_alex'] if k in rows[0]}
    dump(dest/'summary.json',dict(views=len(rows),resolution=[w,h],fixed_poses=True,degree=degree,
         metrics=stats,worst=ordered[0],middle=ordered[len(rows)//2],best=ordered[-1]))
    if reference is not None:
        # Roundoff from world<->normalized PLY may flip a handful of 8-bit values.
        dump(dest/'reload.json',dict(max_channel=max(r['reload_max_channel'] for r in rows),
             worst_frame_mean=max(r['reload_mean_channel'] for r in rows),source_sha256=digest(run/'export/gaussians.ply')))
        if max(r['reload_mean_channel'] for r in rows)>.1:
            raise ValueError('PLY reload differs by more than 0.1 average 8-bit channel units in a view')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['train','export','reload'])
    parser.add_argument('prepared',type=Path)
    parser.add_argument('fuse',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--steps',type=int,default=7000)
    parser.add_argument('--seed-cap',type=int,default=40000)
    parser.add_argument('--source',default='VGGT-1B')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--lpips',action='store_true')
    args=parser.parse_args()
    prep,fuse,run=(p.resolve() for p in (args.prepared,args.fuse,args.run))
    cv2.setNumThreads(1)
    out=run/'train'
    out.mkdir(parents=True,exist_ok=True)
    if args.operation!='train':
        identity=read(out/'identity.json')
        for file,key in [(fuse/'initial.npz','initial_sha256'),(prep/'selection.json','selection_sha256'),
                         (prep/'cameras.npz','cameras_sha256'),(prep/'manifest.json','manifest_sha256')]:
            if digest(file)!=identity[key]:
                raise ValueError(f'Training inputs have changed since optimization: {file}')
        args.width,args.seed_cap,args.pilot,args.source=(identity[k] for k in ('width','seed_cap','pilot','source'))
    data,image,points,colors,seeds=inputs(prep,fuse,args.width,args.seed_cap,args.pilot)
    data['depth_source']=args.source+' optical-z in arbitrary working units'
    if args.operation=='train':
        if (out/'identity.json').exists(): raise FileExistsError(f'Use a new run for a fresh schedule: {run}')
        plan=schedule(len(data['train_indices']),args.steps)
        dump(out/'identity.json',dict(width=args.width,seed_cap=args.seed_cap,actual_seeds=len(seeds),source=args.source,
             pilot=args.pilot,schedule=plan,initial_sha256=digest(fuse/'initial.npz'),selection_sha256=digest(prep/'selection.json'),
             cameras_sha256=digest(prep/'cameras.npz'),manifest_sha256=digest(prep/'manifest.json'),
             train_ids=data['frame_ids'][data['train_indices']].tolist(),dev_ids=data['frame_ids'][data['test_indices']].tolist(),
             git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             trainer_sha256=digest(Path(__file__).parents[2]/'recon/gaussian/train.py'),adapter_sha256=digest(Path(__file__)),
             prepared=str(prep),fuse=str(fuse),gpu_free_before_bytes=torch.cuda.mem_get_info()[0]))
        np.save(out/'init_indices.npy',seeds)
        data['record_step']=checkpoints(out,{n for n in [2000,4000] if n<args.steps},25 if args.pilot else 250)
        (run/'fuse').mkdir(exist_ok=True)
        np.savez(run/'fuse/initial.npz',points=points,colors=colors)
        train(data,out,None,image,dict(steps=args.steps,seed=42,scale_densification=True,depth_lambda=.1,aniso_lambda=.1))
        return
    perceptual=None
    if args.lpips:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        perceptual=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).cuda().eval()
    if args.operation=='export':
        (run/'export').mkdir(exist_ok=True)
        export_scene(run,run/'export',data,name=f'{data["group"]} · {prep.name}',subtitle=data['depth_source'])
        display_metadata(run/'export')
        for ck in [*sorted(out.glob('step-*.pt')),out/'final.pt']:
            saved=torch.load(ck,map_location='cpu',weights_only=False)
            model={k:v.cuda() for k,v in saved['splats'].items()}
            evaluate(run,data,image,model,ck.stem,saved.get('degree',3),perceptual=perceptual)
            del saved,model
    else:
        model=load_export(run/'export/gaussians.ply',data['center'],data['meters_per_unit'])
        evaluate(run,data,image,model,'ply',3,out.parent/'evaluation/final',perceptual=perceptual)
if __name__=='__main__':
    main()
