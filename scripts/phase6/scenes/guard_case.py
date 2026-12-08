"""Exercise the runtime guard by deliberately sending an inadmissible simulation goal."""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage


def build(plan, output):
    output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((plan/'experiment.json').read_text())
    grid=np.load(plan/cfg['costmap']); state=grid['state_2d']; origin=grid['grid_origin_m'][:2]
    dist=ndimage.distance_transform_edt(state==0)*.1
    cases=[]
    for code,label in [(-1,'unknown'),(1,'occupied')]:
        others=ndimage.distance_transform_edt(state!=(-1 if code==1 else 1))*.1
        penalty=ndimage.distance_transform_edt(state!=code)
        candidates=np.argwhere((dist>.34)&(others>np.maximum(.6,dist+.16))&(penalty>0))
        if not len(candidates):continue
        start=max(candidates,key=lambda ij:dist[tuple(ij)])
        destinations=np.argwhere(state==code)
        goal=destinations[np.argmin(np.linalg.norm(destinations-start,axis=1))]
        xy=(origin+(.5+np.array([start,goal]))*.1).tolist()
        cases.append(dict(id='command_toward_'+label,kind='route',waypoints_xy_m=xy,goal_state=code,
                          intended_outcome='virtual_unknown_guard brakes before crossing the margin'))
    if not cases:raise ValueError('No distinct safe start in this scene')
    cfg['cases']=cases;cfg['name']=cfg['scene']+'_guard_control'
    for f in [cfg['costmap'],*cfg['source_layers']]:
        try:os.link(plan/f,output/f)
        except OSError:shutil.copyfile(plan/f,output/f)
    (output/'experiment.json').write_text(json.dumps(cfg,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();build(a.plan,a.output)
