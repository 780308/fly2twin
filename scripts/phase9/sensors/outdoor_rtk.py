"""Measure S80 camera trajectory scale against synchronized differential GNSS fixes."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from trajectory import similarity

REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent / "fly2twin_work"
CAL = Path("/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_outdoor1_20260730")
VIEWS = WORK / "phase4_20261208/s_ablation_01/S80/input/views.json"
FRAMES = REPO / "study/phase4/2026-12-08/S_s20/frame_manifest.csv"


def local_metres(llh):
    # Local WGS84 meridian and prime-vertical radii at the reference latitude.
    lat, lon, h = llh.T
    phi = np.deg2rad(lat[0])
    e2 = 6.6943799901413165e-3
    a = 6378137.0
    denom = 1-e2*np.sin(phi)**2
    return np.stack([np.deg2rad(lon-lon[0])*(a/np.sqrt(denom)+h[0])*np.cos(phi),
                     np.deg2rad(lat-lat[0])*(a*(1-e2)/denom**1.5+h[0]), h-h[0]],axis=1)


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    inputs = {r['name']:r for r in json.loads(VIEWS.read_text()) if r['split']=='train'}
    with FRAMES.open() as f:
        frames = {int(r['record_ns']):r['name'] for r in csv.DictReader(f) if r['split']=='train'}
    bag=CAL/'windows/cal_build_01/raw.bag'
    store=get_typestore(Stores.ROS1_NOETIC)
    gnss, images=[],[]
    with Reader(bag) as reader:
        topic={c.topic:c for c in reader.connections}
        c=topic['/rtk_agent/pvtsln_sync']
        store.register(get_types_from_msg(c.msgdef.data,c.msgtype))
        for conn, record, b in reader.messages(connections=[c,topic['/camera_agent/img_left/compressed']]):
            if conn.topic!=c.topic and record not in frames:
                continue
            m=store.deserialize_ros1(b,conn.msgtype)
            t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
            if conn.topic==c.topic:
                gnss.append((t,m.bestpos_lat,m.bestpos_lon,m.bestpos_hgt,m.bestpos_type.type,
                             m.bestpos_latstd,m.bestpos_lonstd,m.bestpos_hgtstd))
            else:
                images.append((t,record,frames[record]))
    assert len(images)==len(inputs)==80 and len(set(r[2] for r in images))==80
    gt=np.array([r[0] for r in gnss],dtype=np.int64)
    assert np.all(np.diff(gt)>0)
    xyz=local_metres(np.array([r[1:4] for r in gnss]))
    fixes=np.array([r[4] for r in gnss])
    it=np.array([r[0] for r in images],dtype=np.int64)
    j=np.searchsorted(gt,it)
    assert np.all((j>0)&(j<len(gt)))
    gap=gt[j]-gt[j-1]
    ok=np.isin(fixes[j],[48,49,50,56]) & np.isin(fixes[j-1],[48,49,50,56]) & (gap<=220000000)
    tar=xyz[j-1]+((it-gt[j-1])/gap)[:,None]*(xyz[j]-xyz[j-1])
    src=np.array([inputs[r[2]]['c2w'] for r in images])[:,:3,3]
    # Last 1/3 of the admitted time span is reserved before any fitting.
    fit=(it-it[0]) < (it[-1]-it[0])*2/3
    idx=np.flatnonzero(ok&fit)
    test=np.flatnonzero(ok&~fit)
    if len(idx)<4 or len(test)<3:
        raise ValueError(f'insufficient fixed RTK: {len(idx)} fit and {len(test)} check')
    scale,r,t=similarity(src[idx],tar[idx])
    model=scale*src@r.T+t
    err=np.linalg.norm(model-tar,axis=1)
    folds=np.array_split(idx,4)
    sensitivity=[]
    for fold in folds:
        ref=np.setdiff1d(idx,fold)
        sensitivity.append(similarity(src[ref],tar[ref])[0])
    h=np.array([np.linalg.norm((tar[i]-tar[j])[:2])/np.linalg.norm(src[i]-src[j])
                for i in test for j in test if i>j and np.linalg.norm((tar[i]-tar[j])[:2])>1])
    sig=np.array([g[5:] for g in gnss])[j[test]]
    summary=dict(method='Proper Sim(3), unweighted centres, fixed-PVT same device clock. Candidate maps normalized SfM to local ENU metres relative to first GNSS fix. Camera/antenna lever uncorrected.',
      image_count=len(it),pvt_count=len(gt),pvt_types=dict(Counter(str(k) for k in fixes)),
      fit_count=len(idx),test_count=len(test),fit_span_s=(it[idx[-1]]-it[idx[0]])*1e-9,test_span_s=(it[test[-1]]-it[test[0]])*1e-9,
      origin_lat_lon_msl=list(gnss[0][1:4]),candidate_scale_m_per_S80_unit=scale,R=r.tolist(),translation=t.tolist(),
      uncalibrated_gravity_up_candidate_sfm=r[2].tolist(),
      fit_rmse_m=float(np.sqrt(np.mean(err[idx]**2))),heldout_rmse_m=float(np.sqrt(np.mean(err[test]**2))),
      heldout_p50_p95_m=np.percentile(err[test],[50,95]).tolist(),reported_heldout_position_std_m=np.median(sig,axis=0).tolist(),
      heldout_horizontal_chord_per_sfm_chord_ratio_p10_p50_p90=np.percentile(h,[10,50,90]).tolist() if len(h) else None,
      heldout_horizontal_chord_count=len(h),fit_scales_leave_quarter_out=sensitivity,
      fit_singular_values_m=np.linalg.svd(tar[idx]-tar[idx].mean(0),compute_uv=False).tolist(),
      heldout_displacement_m=np.linalg.norm(tar[test[-1]]-tar[test[0]]),
      max_timestamp_bracket_s=float(gap[ok].max()*1e-9),
      inputs={})
    for p in [VIEWS,FRAMES,bag,CAL/'metadata/calibration.yaml',Path(__file__),Path(__file__).with_name('trajectory.py')]:
        with p.open('rb') as f: summary['inputs'][str(p)]=streamed(f)
    (out/'metric_alignment.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'fixed_trajectory.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['name','device_ns','record_ns','role','valid_fixed','gap_ms','east','north','up','fit_e','fit_n','fit_u','error_m'])
        for i,(ns,rec,name) in enumerate(images):
            w.writerow([name,ns,rec,'fit' if fit[i] else 'holdout',ok[i],gap[i]*1e-6,*tar[i],*model[i],err[i]])
    print(json.dumps({k:v for k,v in summary.items() if k!='inputs'},indent=2))


def streamed(file):
    h=hashlib.sha256()
    for block in iter(lambda:file.read(2**20),b''):
        h.update(block)
    return h.hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
