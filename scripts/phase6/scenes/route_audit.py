"""Evaluate the full robot envelope, fixtures and measured corridor widths."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare import Field, MARGIN, RADIUS


def corridor(state, origin, points):
    # Ray march across the reference centreline in each direction. A measured
    # boundary may be either occupied or unobserved. Report both endpoints.
    width=10.; record=None; samples=0
    distances=np.arange(0.,4.001,.001)
    for a,b in zip(points,points[1:]):
        delta=b-a; normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
        for p in np.linspace(a,b,max(2,int(np.linalg.norm(delta)/.01)+1)):
            reach=[]; limits=[]
            for sign in [-1,1]:
                xy=p+sign*distances[:,None]*normal
                ij=np.floor((xy-origin)/.1).astype(int)
                inside=np.all((ij>=0)&(ij<state.shape),axis=1)
                code=np.full(len(ij),-1,dtype=int)
                code[inside]=state[tuple(ij[inside].T)]
                bad=np.flatnonzero(code!=0)
                if not len(bad):break
                reach.append(float(distances[bad[0]]));limits.append(int(code[bad[0]]))
            samples+=1
            if len(reach)==2 and sum(reach)<width:
                width=sum(reach)
                record=dict(center_xy_m=p.tolist(),normal_xy=normal.tolist(),first_blocked_distances_m=reach,
                            boundary_codes=limits,width_lower_m=width-.002,width_upper_m=width)
    if record is None: raise ValueError('No bounded cross section')
    return dict(cross_sections_tested=samples,**record)


def analyze(plan,execution,destination):
    experiment=json.loads((plan/'experiment.json').read_text())
    grid=np.load(plan/'costmap.npz');state=grid['state_2d'];origin=grid['grid_origin_m'][:2]
    receipt=json.loads((execution/'physx_execution.json').read_text());result={}
    for definition,run in zip(experiment['cases'],receipt['executions'],strict=True):
        if definition['id']!=run['id']:raise ValueError('Case order changed')
        with (execution/run['trajectory_file']).open() as f: rows=list(csv.DictReader(f))
        xy=np.array([[float(r['x_m']),float(r['y_m'])] for r in rows])
        field=Field(state,origin,definition['fixture_boxes'])
        distance=field.distances(xy)-RADIUS
        # One-Lipschitz bound on the continuous linear interpolant of adjacent true
        # poses. A circular all-heading envelope also covers yaw changes.
        segments=np.minimum(distance[1:],distance[:-1])-np.linalg.norm(np.diff(xy,axis=0),axis=1)/2
        item=dict(state_rows=len(rows),swept_intervals=len(segments),envelope_radius_m=RADIUS,
                  conservative_including_fixtures_m=float(segments.min()),
                  physics_contact_segments_n=run['collision_events_n'])
        if run['kind']=='route':
            item['meets_margin']=bool(segments.min()>=MARGIN)
            if not item['meets_margin']:raise ValueError((run['id'],item))
        if run['id']=='narrow':
            item['cross_section']=corridor(state,origin,np.asarray(definition['waypoints_xy_m']))
            # A regression with a wider disc tests the same measured reference.
            item['wide_test_radius_m']=.25
            item['wide_same_path_min_m']=float(segments.min()- (.25-RADIUS))
            item['wide_same_path_pass']=bool(item['wide_same_path_min_m']>=MARGIN)
        result[run['id']]=item
    destination.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('execution',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();analyze(args.plan,args.execution,args.output)
