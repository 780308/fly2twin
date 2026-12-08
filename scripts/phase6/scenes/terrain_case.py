"""Pair uphill/downhill trials on exactly the same finite, measured S20 support."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np


def make(plan,out):
    out.mkdir(parents=True,exist_ok=False)
    exp=json.loads((plan/'experiment.json').read_text())
    path=next(c['waypoints_xy_m'] for c in exp['cases'] if c['id']=='straight')
    p=np.asarray(exp['floor_plane_z']);xy=np.asarray(path)
    if xy[1]@p[:2]>xy[0]@p[:2]:xy=xy[::-1]
    dz=float((xy[1]-xy[0])@p[:2])
    if abs(dz)<.003:raise ValueError('Measured grade too small for a paired trial')
    exp['cases']=[dict(id=label,waypoints_xy_m=order.tolist(),measured_plane_dz_m=dh,fixture_boxes=[])
                  for label,order,dh in [('downhill',xy,dz),('uphill',xy[::-1],-dz)]]
    exp['name']='s20_grade'
    for file in [exp['costmap'],*exp['source_layers']]:shutil.copyfile(plan/file,out/file)
    (out/'experiment.json').write_text(json.dumps(exp,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();make(a.plan,a.output)
