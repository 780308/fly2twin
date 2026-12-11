"""Check the frozen visual trajectory and its depth against same-window RTK and FAST-LIO."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation
from trajectory import similarity
from outdoor_rtk import WORK,VIEWS,FRAMES,CAL,streamed

RUN=Path(os.environ.get('FLY2TWIN_PHASE9_WORK', WORK/'phase9_20261211')).resolve()
STORE=get_typestore(Stores.ROS1_NOETIC)


def stamp(msg):
    s=msg.header.stamp
    return s.sec*10**9+s.nanosec


def read_lio(bag):
    times, centres, cloud_times, clouds=[],[],[],[]
    with Reader(bag) as reader:
        for c, _, buf in reader.messages():
            m=STORE.deserialize_ros1(buf,c.msgtype)
            if c.topic=='/Odometry':
                p=m.pose.pose.position
                times.append(stamp(m));centres.append([p.x,p.y,p.z])
            elif c.topic=='/cloud_registered':
                assert [(f.name,f.offset,f.datatype) for f in m.fields[:3]]==[('x',0,7),('y',4,7),('z',8,7)]
                assert not m.is_bigendian and m.height==1 and m.point_step%4==0
                xyz=np.frombuffer(m.data,'<f4').reshape(-1,m.point_step//4)[:,:3].copy()
                cloud_times.append(stamp(m)); clouds.append(xyz[np.isfinite(xyz).all(1)])
    times=np.array(times)
    assert np.all(np.diff(times)>0) and np.array_equal(times,cloud_times)
    return times,np.array(centres),clouds


def robust(x,y,fit):
    # Fixed 35 cm consensus accounts for antenna/body offset and RTK uncertainty.
    rng=np.random.default_rng(42)
    best=None
    for i in range(1000):
        sel=rng.choice(fit,4,replace=False)
        s,r,t=similarity(x[sel],y[sel])
        e=np.linalg.norm(y[fit]-(s*x[fit]@r.T+t),axis=1)
        inliers=fit[e<.35]
        key=(len(inliers),-np.median(e))
        if best is None or key>best[0]:
            best=(key,inliers)
    chosen=best[1]
    if len(chosen)<5:
        raise ValueError('too few candidates for a rigidly consistent segment')
    for i in range(5):
        s,r,t=similarity(x[chosen],y[chosen])
        e=np.linalg.norm(y-(s*x@r.T+t),axis=1)
        selected=fit[e[fit]<.35]
        if np.array_equal(chosen,selected):
            break
        chosen=selected
    s,r,t=similarity(x[chosen],y[chosen])
    e=np.linalg.norm(y-(s*x@r.T+t),axis=1)
    return s,r,t,e,chosen


def evaluate_depth(row,cloud,s,r,t):
    c2w=np.array(row['c2w'])
    center=s*r@c2w[:3,3]+t
    cam=(cloud-center)@(r@c2w[:3,:3])
    cam=cam[(cam[:,2]>.5)&(cam[:,2]<25)]
    k=np.array(row['K'])
    uv=np.rint((cam@k.T)[:,:2]/cam[:,2:]).astype(int)
    w,h=row['width'],row['height']
    keep=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    uv=uv[keep]
    z=np.full(h*w,np.inf)
    np.minimum.at(z,uv[:,1]*w+uv[:,0],cam[keep,2])
    with np.load(row['depth']) as d:
        ref=d['depth_z'].ravel()*s*row['depth_to_world_scale']
        ok=d['valid'].ravel()&np.isfinite(z)&np.isfinite(ref)&(ref>0)
    if ok.sum()<20:
        return int(ok.sum()),None,None
    e=np.abs(z[ok]-ref[ok])
    return int(len(e)),float(np.median(e)),float(np.mean(e<.20))


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    with (RUN/'outdoor_rtk_001/fixed_trajectory.csv').open() as f: rows=list(csv.DictReader(f))
    vs=json.loads(VIEWS.read_text());v={r['name']:r for r in vs}
    dev={r['record_ns']:r for r in vs if r['split']=='test'}
    dev_seen=[]
    with Reader(CAL/'windows/cal_build_01/raw.bag') as reader:
        c=next(c for c in reader.connections if c.topic=='/camera_agent/img_left/compressed')
        for _,record,buf in reader.messages(connections=[c]):
            if record in dev:
                m=STORE.deserialize_ros1(buf,c.msgtype)
                dev_seen.append((dev[record],stamp(m)))
    assert len(dev_seen)==8
    bag=RUN/'outdoor_lio_001/records/consumer_topics.bag'
    times,centres,clouds=read_lio(bag)
    x=np.array([v[a['name']]['c2w'] for a in rows])[:,:3,3]
    q=np.array([int(a['device_ns']) for a in rows])
    assert q.min()>times.min() and q.max()<times.max()
    ep=times[0]
    def interp(qn):
        return np.column_stack([np.interp(qn-ep,times-ep,a) for a in centres.T])
    odom=interp(q)
    rtk=np.array([[float(a[k]) for k in ('east','north','up')] for a in rows])
    tr=np.array([i for i,a in enumerate(rows) if a['role']=='fit' and a['valid_fixed']=='True'])
    te=np.array([i for i,a in enumerate(rows) if a['role']=='holdout' and a['valid_fixed']=='True'])
    result={'live_odometry_count':len(times),'cloud_frames':len(clouds),'cloud_returns':sum(map(len,clouds))}
    for key,data in [('RTK',rtk),('FAST_LIO',odom)]:
        s,r,t,e,chosen=robust(x,data,tr)
        summary=dict(scale=s,rotation=r.tolist(),translation=t.tolist(),fit_count=len(tr),fit_inliers=len(chosen),
          rejected_fit_frames=[rows[i]['name'] for i in np.setdiff1d(tr,chosen)],
          heldout_frames=[rows[i]['name'] for i in te],heldout_errors_m=e[te].tolist(),
          inlier_rmse_m=float(np.mean(e[chosen]**2)**.5),holdout_rmse_m=float(np.mean(e[te]**2)**.5),
          heldout_counts_le_35cm=int(np.sum(e[te]<=.35)))
        if key=='FAST_LIO':
            dev_centers=np.array([a['c2w'] for a,_ in dev_seen])[:,:3,3]
            dev_error=np.linalg.norm(s*dev_centers@r.T+t-interp(np.array([n for _,n in dev_seen])),axis=1)
            summary['development_errors_m']={a['name']:float(d) for (a,_),d in zip(dev_seen,dev_error)}
            # Alternative using all training views and held-out development camera centres.
            sc,rr,tt,ee,fit2=robust(x,odom,np.arange(len(rows)))
            de=np.linalg.norm(sc*dev_centers@rr.T+tt-interp(np.array([n for _,n in dev_seen])),axis=1)
            summary['all_training_arm']=dict(scale=sc,rotation=rr.tolist(),translation=tt.tolist(),
                 inliers=len(fit2),dev_rmse_m=float(np.mean(de**2)**.5),dev_residuals_m=de.tolist())
            summary['depth_rows']=[]
            for i in te:
                j=int(np.argmin(abs(times-q[i])))
                pts=np.concatenate(clouds[max(0,j-3):j+4])
                n,delta,frac=evaluate_depth(v[rows[i]['name']],pts,s,r,t)
                summary['depth_rows'].append(dict(name=rows[i]['name'],paired_pixels=n,median_abs_z_m=delta,fraction_under_20cm=frac))
        result[key]=summary
    raw_gravity=np.loadtxt(RUN/'outdoor_lio_001/Log/mat_pre.txt')[:,-3:]
    g=np.median(raw_gravity,axis=0)
    g/=np.linalg.norm(g)
    result['up_lio']=(-g).tolist()
    up_sfm=-g@np.array(result['FAST_LIO']['rotation'])
    result['up_sfm_from_lio']=up_sfm.tolist()
    result['difference_to_rtk_up_deg']=float(np.degrees(np.arccos(np.clip(up_sfm@np.array(result['RTK']['rotation'])[2],-1,1))))
    result['inputs']={}
    for p in [bag,VIEWS,FRAMES,RUN/'outdoor_rtk_001/fixed_trajectory.csv',Path(__file__),Path(__file__).with_name('trajectory.py')]:
        with p.open('rb') as f: result['inputs'][str(p)]=streamed(f)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:[v['scale'],v['fit_inliers'],v['holdout_rmse_m']] for k,v in result.items() if k in ('RTK','FAST_LIO')}))
    print('up difference deg',result['difference_to_rtk_up_deg'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
