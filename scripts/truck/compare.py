"""Aggregate fixed-view, paired and cost measurements without mixing image domains."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from recon.io.common import dump,digest


def read(p):return json.loads(p.read_text())
def csv_read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(root,target):
    target.mkdir(parents=True,exist_ok=True);records=[];scores=[]
    domains={};curves=[]
    for run in sorted(root.iterdir()):
        if not (run/'evaluation/ply/summary.json').is_file():continue
        identity=read(run/'train/identity.json')
        if identity['pilot']:continue
        stats=read(run/'train/train_stats.json');meta=read(run/'evaluation/ply/summary.json')
        ctx=Path(identity['prepared']);fusion=read(Path(identity['fuse'])/'report.json')
        rows=csv_read(run/'evaluation/ply/views.csv')
        src=csv_read(ctx/'frame_map.csv'); hashes={r['frame_id']:r['image_sha256'] for r in src}
        key=tuple((r['frame_id'],hashes[r['frame_id']]) for r in rows),tuple(meta['resolution'])
        domains.setdefault(key,{})[run.name]=np.array([[float(r[k]) for k in ['psnr','ssim']] for r in rows])
        lp=run/'evaluation/ply/lpips.json'
        records.append(dict(run=run.name,group=ctx.name,depth=identity['source'],train=len(identity['train_ids']),dev=len(rows),
            width=meta['resolution'][0],height=meta['resolution'][1],steps=stats['completed_steps'],seed_points=identity['actual_seeds'],
            points=fusion['points'],gaussians=stats['final_gaussians'],psnr_mean=meta['metrics']['psnr']['mean'],psnr_median=meta['metrics']['psnr']['median'],
            ssim_mean=meta['metrics']['ssim']['mean'],ssim_median=meta['metrics']['ssim']['median'],lpips_mean=read(lp)['mean'] if lp.is_file() else None,
            min_visits=stats['min_frame_visits'],max_visits=stats['max_frame_visits'],train_seconds=stats['train_seconds'],
            peak_allocated_gib=stats['peak_allocated_gib'],peak_reserved_gib=stats['peak_reserved_gib'],worst_id=meta['worst']['frame_id'],
            worst_psnr=meta['worst']['psnr'],model_sha256=read(run/'evaluation/ply/reload.json')['source_sha256']))
        for ck in ['step-2000','step-4000','final']:
            m=run/'evaluation'/ck/'summary.json'
            if m.is_file():
                v=read(m)['metrics'];curves.append(dict(run=run.name,checkpoint=ck,views=len(rows),psnr=v['psnr']['mean'],ssim=v['ssim']['mean']))
        for r in rows: scores.append(dict(run=run.name,frame_id=r['frame_id'],psnr=r['psnr'],ssim=r['ssim'],valid_pixels=r['valid_pixels'],ssim_centers=r['ssim_centers']))
    if not records:raise ValueError('No completed formal evaluations')
    write(target/'aggregate.csv',records);write(target/'fixed-views.csv',scores);write(target/'checkpoints.csv',curves)
    comparisons=[]
    for key,group in domains.items():
        for i,a in enumerate(sorted(group)):
            for b in sorted(group)[i+1:]:
                diff=group[b]-group[a];comp=dict(first=a,second=b,matched_views=len(diff),width=key[1][0],height=key[1][1])
                for j,k in enumerate(['psnr','ssim']):
                    comp[k+'_second_minus_first_mean']=float(diff[:,j].mean());comp[k+'_wins']=int((diff[:,j]>0).sum())
                comparisons.append(comp)
    if comparisons:write(target/'paired.csv',comparisons)
    dump(target/'identity.json',dict(runs=[r['run'] for r in records],
          image_comparison='Pair only identical ordered image IDs, original RGB SHA-256 and evaluated resolution. All trials use fixed cameras, no evaluation image fitting.',
          aggregate_sha256=digest(target/'aggregate.csv')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();summarize(a.runs,a.out)
