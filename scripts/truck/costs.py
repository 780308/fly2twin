"""Tabulate measured stage costs, separating actual forward passes from reused predictions."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

from recon.io.common import dump
def read(p):return json.loads(p.read_text())
def gib(path):
    return int(subprocess.check_output(['du','-s','--block-size=1',str(path)]).split()[0])/2**30
def summarize(work):
    truck=work/'truck'; cost=truck/'comparison';cost.mkdir(parents=True,exist_ok=True);rows=[]
    def add(stage,arm,seconds,unit,peak=None):
        rows.append(dict(stage=stage,run=arm,seconds=seconds,timing_scope=unit,peak_reserved_gib=peak))
    for d in sorted(truck.rglob('sfm.json')):
        j=read(d)
        if 'mapping_seconds' in j:
            scope='mapping with existing features and matches' if j.get('reused_database') else 'CPU feature extraction, matching and mapping'
            add('SfM',str(d.parent.relative_to(truck)),j.get('seconds'),scope)
    seen_calls=set()
    for p in sorted(truck.glob('*/depth/*/windows.json')):
        j=read(p);prefix=str(p.parent.relative_to(truck))
        if j.get('prediction_reused_from') or j.get('reused_from'):
            add('depth reuse',prefix,None,'existing raw windows, new cameras for fusion');continue
        seconds=0;count=0;peaks=[];shared=0
        for fp in p.parent.glob('*/report.json'):
            w=read(fp)
            if 'forward_seconds' not in w:continue
            key=w.get('utc'),w.get('prediction_sha256')
            if all(key) and key in seen_calls:
                shared+=1
                continue
            seen_calls.add(key)
            count+=1;seconds+=w['forward_seconds']
            for k in ['cuda_reserved_peak_mib','peak_reserved_mib','peak_reserved_mb']:
                if k in w:peaks.append(w[k]/1024)
            if w.get('memory',{}).get('peak_reserved_mib'):peaks.append(w['memory']['peak_reserved_mib']/1024)
        if count:add('depth forward',prefix,seconds,f'{count} model forwards excluding model loading and disk IO',max(peaks,default=None))
        if shared:add('depth reuse',prefix,None,f'{shared} shared reports with matching forward timestamps and prediction hashes, timed once')
    for p in sorted(truck.glob('*/fuse/*/report.json')):
        j=read(p);add('fusion',str(p.parent.relative_to(truck)),j.get('seconds'),'CPU scale, support and cloud fusion')
    for d in sorted((truck/'runs').glob('*/train/train_stats.json')):
        j=read(d);add('training',d.parents[1].name,j['train_seconds'],f"{j['completed_steps']} updates",j['peak_reserved_gib'])
    for q,field,stage in [('*/video/report.json','gpu_render_and_encode_wall_s','walkthrough'),('*/surface/asset.json','elapsed_s','surface and raycasting')]:
        for d in sorted((truck/'runs').glob(q)):
            j=read(d);add(stage,d.parents[1].name,j[field],'wall clock')
    for d in sorted(truck.glob('*/laser/*/summary.json')):
        j=read(d);add('laser evaluation',str(d.parent.relative_to(truck)),j['elapsed_s'],'CPU read, crop, registration and distances')
    with (cost/'costs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    entries=[work/'data',work/'models',work/'environment/truck',truck]
    dump(cost/'storage.json',dict(allocated_gib={str(p.relative_to(work)):gib(p) for p in entries},method='du allocated bytes; hard links counted once per root; shared pre-existing environments excluded'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);summarize(p.parse_args().work.resolve())
