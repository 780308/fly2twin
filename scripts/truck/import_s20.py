"""Prepare the frozen 80+8 S20 comparison using its measured camera arrays and legacy work transform."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from recon.io.common import dump,digest

p=argparse.ArgumentParser(description=__doc__);p.add_argument('historical_input',type=Path);p.add_argument('frozen_native',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=True)
v=sorted(json.loads(a.historical_input.read_text()),key=lambda r:r['id']); contract=json.loads((a.frozen_native/'train.json').read_text())
evaluation=json.loads((a.frozen_native/'evaluation.json').read_text())
ids=np.array([x['id'] for x in v])
if len(np.unique(ids))!=len(v) or (np.diff(ids)<=0).any():raise ValueError('Repeated or unsorted historical views')
train=np.flatnonzero([r['split']=='train' for r in v]);dev=np.flatnonzero([r['split']=='test' for r in v])
assert ids[train].tolist()==[r['id'] for r in contract['training']] and ids[dev].tolist()==[r['id'] for r in evaluation['views']]
origin=np.array(contract['working_origin_scene_unit']);s=contract['working_units_per_scene_unit']
pose=np.array([r['c2w'] for r in v]);src=pose.copy();pose[:,:3,3]=(pose[:,:3,3]-origin)*s
size=[v[0]['width'],v[0]['height']];assert all([r['width'],r['height']]==size for r in v)
stamp=np.array([r['record_ns'] for r in v]);K=np.array([r['K'] for r in v])
np.savez(out/'cameras.npz',frame_ids=ids,c2w=pose,source_c2w=src,K=K,resolution=size,timestamp_ns=stamp)
frames=[dict(frame_id=r['id'],path=r['image'],mask=r['mask'],timestamp_ns=r['record_ns']) for r in v]
dump(out/'manifest.json',dict(resolution=size,frames=frames,camera_units='arbitrary',timestamp_kind='S20 recorded timestamps'))
dump(out/'selection.json',dict(train_indices=train.tolist(),test_indices=dev.tolist(),train_frame_ids=ids[train].tolist(),holdout_frame_ids=ids[dev].tolist(),test_frame_ids=ids[dev].tolist(),interpolation_frame_ids=[]))
M=np.eye(4);M[:3,:3]*=s;M[:3,3]=-s*origin
dump(out/'source_to_work.json',dict(source_manifest=str(a.historical_input.resolve()),sha256=digest(a.historical_input),scale=s,source_to_work=M.tolist(),work_to_source=np.linalg.inv(M).tolist(),units='arbitrary',mask='historical observed image grid'))
with (out/'frame_map.csv').open('w',newline='') as f:
    cols=['frame_id','path','mask','timestamp_ns','split','image_sha256','mask_sha256'];w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
    for r in frames:w.writerow(dict(**r,split='train' if r['frame_id'] in ids[train] else 'dev',image_sha256=digest(Path(r['path'])),mask_sha256=digest(Path(r['mask']))))
print(len(train),len(dev),size,s)
