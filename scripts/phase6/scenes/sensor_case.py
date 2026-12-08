"""Create a new sensor trial whose planner receives only the original known map."""
import argparse
import json
import os
from pathlib import Path
import shutil


def run(plan, out):
    out.mkdir(parents=True,exist_ok=False)
    data=json.loads((plan/'experiment.json').read_text())
    for name in [*data['source_layers'],data['costmap']]:
        try: os.link(plan/name,out/name)
        except OSError:shutil.copyfile(plan/name,out/name)
    # Use the actual straight route on the accepted floor9 patch. The physical
    # obstacle is supplied only to the simulator and is absent from the costmap.
    case=next(c for c in data['cases'] if c['id']=='straight').copy()
    case['id']='unexpected_obstacle';case['live_sensor']=True;case['start_yaw_rad']=0.
    a,b=case['waypoints_xy_m'];x=a[0]+.65*(b[0]-a[0]);y=a[1]+.65*(b[1]-a[1])
    p=data['floor_plane_z'];z=p[0]*x+p[1]*y+p[2]
    case['fixture_boxes']=[dict(name='unmapped_test_block',center=[x,y,z+.075],size=[.08,.10,.15])]
    case['sensor_config']=dict(translation_from_base_m=[.065,0.,.085],floor_plane_z=p,
        orientation_from_base_xyzw=[0.,0.,0.,1.],frequency_hz=10,fan_deg=[-60,60],beams=61,
        range_m=.90,alert_range_m=.53,return_rule='closest PhysX hit, known-free discrepancy, minimum two beams',
        local_grid_m=.05,pose_source='simulator ground truth',time_source='physics tick')
    data['cases']=[case];data['name']='s20_l2'
    (out/'experiment.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();run(args.plan,args.output)
