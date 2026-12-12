from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from scipy.spatial.transform import Rotation

OUT=Path(__file__).resolve().parent
WORK=OUT.parents[1]
RUN=WORK/'phase9_20261211'
REPO=WORK.parent/'fly2twin'
DATA=Path('/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_outdoor1_20260730')
LIO=RUN/'outdoor_lio_001/records/consumer_topics.bag'
RAW=DATA/'windows/cal_build_01/raw.bag'
META=DATA/'metadata/info.bag'
STORE=get_typestore(Stores.ROS1_NOETIC)


def stamp(t):
    return t.sec*10**9+t.nanosec


def mcu(msg):
    t=datetime(msg.year,msg.month,msg.day,msg.hour,msg.minute,msg.second,tzinfo=timezone.utc)
    return int(t.timestamp())*10**9+int(msg.microsecond)*1000


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read(path,topics):
    with Reader(path) as archive:
        links=[c for c in archive.connections if c.topic in topics]
        for c in links:
            STORE.register(get_types_from_msg(c.msgdef.data,c.msgtype))
        for c,record,data in archive.messages(connections=links):
            yield c.topic,record,STORE.deserialize_ros1(data,c.msgtype)


def pct(y):
    return np.percentile(y,[0,5,50,95,100]).tolist()


def fit(source,target):
    x=source-source.mean(0); y=target-target.mean(0)
    rotation,_=Rotation.align_vectors(y,x)
    a=rotation.apply(x)
    scale=float(np.sum(a*y)/np.sum(a*a))
    translation=target.mean(0)-scale*rotation.apply(source.mean(0))
    return scale,rotation,translation


def rms(x):
    return float(np.mean(np.square(x))**.5)


def select_nearest(domain, query):
    j=np.searchsorted(domain,query).clip(1,len(domain)-1)
    return np.where(abs(domain[j]-query)<abs(domain[j-1]-query),j,j-1)


def position(stamps,points,queries):
    assert np.all(np.diff(stamps)>0)
    if min(queries)<stamps[0] or max(queries)>stamps[-1]:
        raise ValueError('extrapolation')
    return np.column_stack([np.interp(queries-stamps[0],stamps-stamps[0],series) for series in points.T])


source_path=WORK/'phase4_20261208/s_ablation_01/S80/input/views.json'
source_rows={r['name']:r for r in json.loads(source_path.read_text()) if r['split']=='train'}
training_rows=[r for r in rows(OUT/'outdoor1_raw_frame_identity.csv') if r['role']=='train']
bridge_rows=[r for r in rows(OUT/'outdoor1_raw_frame_identity.csv') if r['role']=='bridge_training_candidate']
bridge_cfg={f'left_{int(v["source_frame"]):06d}':v for v in rows(REPO/'study/phase5/2026-12-08/P1_s20_rgb_coverage/candidate_frames.csv') if v['assigned_role']=='train'}
names=np.array([r['frame'] for r in training_rows]); frames=np.array([int(n[5:]) for n in names]);
source=np.array([source_rows[n]['c2w'] for n in names])[:,:3,3]; t=np.array([int(r['header_ns']) for r in training_rows]); record=np.array([int(r['record_ns']) for r in training_rows]);
hold=np.array([r['rtk_model_split']=='holdout' and r['rtk_fixed_pair']=='True' for r in training_rows]); fixed_train=np.array([r['rtk_model_split']=='fit' and r['rtk_fixed_pair']=='True' for r in training_rows]); early=frames<=941; main=fixed_train&~early
assert [len(t),int(main.sum()),int(fixed_train.sum()),int(hold.sum()),int(early.sum())]==[80,52,60,17,8]
li=[];rtk=[]; timed={}
for _,_,msg in read(LIO,{'/Odometry'}):
    p=msg.pose.pose.position;q=msg.pose.pose.orientation;li.append((stamp(msg.header.stamp),[p.x,p.y,p.z],[q.x,q.y,q.z,q.w]))
for topic,b,msg in read(RAW,{'/rtk_agent/pvtsln_sync','/rtk_agent/pvtsln'}):
    timed.setdefault(topic, []).append((b,stamp(msg.header.stamp)))
    if topic.endswith('_sync'):
        rtk.append((stamp(msg.header.stamp),[msg.bestpos_lat,msg.bestpos_lon,msg.bestpos_hgt],msg.bestpos_type.type))
lt=np.array([v[0] for v in li]); lp=np.array([v[1] for v in li]); rt=np.array([v[0] for v in rtk]); fixes=np.array([v[2] for v in rtk]);
gps=np.array([v[1] for v in rtk]); phi=np.deg2rad(gps[0,0]); e2=.00669437999014; factor=1-e2*np.sin(phi)**2; a=6378137.;
metres=np.column_stack((np.deg2rad(gps[:,1]-gps[0,1])*(a/factor**.5+gps[0,2])*np.cos(phi),np.deg2rad(gps[:,0]-gps[0,0])*(a*(1-e2)/factor**1.5+gps[0,2]),gps[:,2]-gps[0,2]))

vendor=DATA/'windows/cal_build_01/frame_pose.txt'; raw_vendor=[line.split() for line in vendor.read_text().splitlines() if not line.startswith('#') and line.strip()];
vt=np.array([int(s[0].split('.')[0])*10**9+int(s[0].split('.')[1].ljust(9,'0')) for s in raw_vendor]); vp=np.array([[float(value) for value in row[1:4]] for row in raw_vendor]);
unique=np.unique(vt,return_index=True)[1]; vt=vt[unique];vp=vp[unique];
left_right=np.load(OUT/'outdoor1_left_right_time_ledger.npz'); left=left_right['left']; right=left_right['right'];
near_right=select_nearest(right[:,2],t)
meta_shot=[];meta_sync=[];trigger=[]
for topic,b,msg in read(META,{'/sharevins/shot','/camera_agent/shot_trigger','/ssync/sync_time'}):
    if topic=='/sharevins/shot':
        meta_shot.append((mcu(msg),b,msg.id,msg.photo_num))
    elif topic=='/ssync/sync_time':
        meta_sync.append((stamp(msg.sync_time),stamp(msg.pps_time),stamp(msg.rtk_time)))
    else:
        trigger.append((b,stamp(msg.header.stamp),msg.img_view,msg.shutter_mode,msg.interval_set))
meta_shot=np.array(sorted(meta_shot)); near_mcu=select_nearest(meta_shot[:,0],t); meta_sync=np.array(sorted(meta_sync));
nearest_trigger=select_nearest(np.array([x[0] for x in trigger]),record)
idx_a=int(np.where(frames==941)[0][0]);idx_b=int(np.where(frames==962)[0][0]);


def timing_group(mask):
    return {'count':int(mask.sum()),'left_header_minus_nearest_mcu_ms_q':pct((t[mask]-meta_shot[near_mcu[mask],0])/1e6),
            'nearest_mcu_unique':len(set(near_mcu[mask])),'same_rhs_mcu_id_minus_left_cam_seq':dict(Counter(int(meta_shot[near_mcu[i],2])-int(training_rows[i]['ROS_sequence']) for i in np.flatnonzero(mask))),
            'right_nearest_header_minus_left_ms_q':pct((right[near_right[mask],2]-t[mask])/1e6),
            'nearest_right_unique':len(set(near_right[mask])),
            'left_record_minus_nearest_bag_trigger_ms_q':pct([(record[i]-trigger[nearest_trigger[i]][0])/1e6 for i in np.flatnonzero(mask)]),
            'delta_record_minus_header_relative_to_first_ms_q':pct(((record[mask]-t[mask])-(record[0]-t[0]))/1e6)}


def perform(label, times, target, q, baseline_gate):
    point=position(times,target,q)
    main0=fit(source[main],point[main]); all0=fit(source[fixed_train],point[fixed_train]);
    main_prediction=main0[0]*main0[1].apply(source)+main0[2]
    raw_error=np.linalg.norm(main_prediction-point,axis=1)
    strict=all0[0]*all0[1].apply(source)+all0[2]
    both=np.linalg.norm(strict-point,axis=1)
    correction=(point-main_prediction)[np.flatnonzero(early)[:5]].mean(0)
    early_check=np.flatnonzero(early)[5:]
    early_adjusted=np.linalg.norm(main_prediction[early_check]+correction-point[early_check],axis=1)
    early_track=fit(source[early],point[early]);
    return {'main_train_52':{'scale_m_per_s80_unit':main0[0],'fit_rmse_m':rms(raw_error[main]),'holdout_rmse_m':rms(raw_error[hold]),'all80_diagnostic_rmse_m':rms(raw_error),'early8_diagnostic_rmse_m':rms(raw_error[early]),'early8_diagnostic_error_range_m':list(map(float,[raw_error[early].min(),raw_error[early].max()]))},
            'strict_all_training60':{'scale_m_per_s80_unit':all0[0],'holdout_rmse_m':rms(both[hold]),'fit_rmse_m':rms(both[fixed_train])},
            'breakpoint_941_to_962':{'known_metric_signal_m':float(np.linalg.norm(point[idx_a]-point[idx_b])),
                                     'visual_main_scale_m':float(np.linalg.norm(main_prediction[idx_a]-main_prediction[idx_b])),
                                     'early_elective_translation_diagnostic_norm_m':float(np.linalg.norm(correction)),
                                     'three_later_early_checks_with_translation_rmse_m':rms(early_adjusted),
                                     'fit_only_early8_local_scale_m_per_s80_unit':early_track[0]},
            'point':point,'pred':main_prediction,'fit':main0}


summary={'split':{'S80_RGB_training':80,'metric_fit':60,'metric_robust_inliers':52,'metric_holdout':17,'RTK_nonfixed':3,
                  'protected_bridge_rgb_decoded':False},
         'clock_groups':{'all80':timing_group(np.ones(80,bool)),'holdout17':timing_group(hold),'early8':timing_group(early)},
         'pps_pairs':{'raw_metadata_samples':len(meta_sync),'nearest_sync_minus_left_device_ms_q':pct((meta_sync[select_nearest(meta_sync[:,0],t),0]-t)/1e6),
                      'linux_minus_sync_offset_variation_ms_q':pct(((meta_sync[:,1]-meta_sync[:,0])-int(np.median(meta_sync[:,1]-meta_sync[:,0])))/1e6)},
         'rtk_sync_messages':{k:{'messages':len(v),'median_bag_minus_header_ns':float(np.median([b-t0 for b,t0 in v]))} for k,v in timed.items()}}

transforms={}
for label,times,pts,q in [('RTK',rt,metres,t),('FAST_LIO',lt,lp,t),('vendor_frame_pose_linux_record',vt,vp,record)]:
    result=perform(label,times,pts,q,True)
    transforms[label]={k:result.pop(k) for k in ['point','pred','fit']}
    if label.startswith('vendor'):
        result['nearest_vendor_pose_stamp_gap_ms_q']=pct(abs(vt[select_nearest(vt,record)]-record)/1e6)
        result['vendor_clock_model']='Linux bag time; supplier frame origin and axes are not independently verified.'
    summary[label]=result

clock=[]
for off in range(-6000,6001,25):
    p=position(lt,lp,t+off*10**6)
    s0,r0,o0=fit(source[fixed_train],p[fixed_train]); err=np.linalg.norm(s0*r0.apply(source)+o0-p,axis=1)
    p52,r52,o52=fit(source[main],p[main]); err52=np.linalg.norm(p52*r52.apply(source)+o52-p,axis=1)
    clock.append({'dt_ms':off,'fit_60_m':rms(err[fixed_train]),'evaluation17_m':rms(err[hold]),'fit52_m':rms(err52[main]),'evaluation17_robust_fit_m':rms(err52[hold]),'diagnostic80_robust_fit_m':rms(err52),'early8_m':rms(err52[early]),
                  'metric_break_displacement_m':float(np.linalg.norm(p[idx_a]-p[idx_b])), 'visual_scaled_break_m':float(p52*np.linalg.norm(source[idx_a]-source[idx_b]))})
small=[x for x in clock if abs(x['dt_ms'])<=100]
summary['constant_offset_sweep_FAST_LIO']={'strategy':'scan ±6 s in 25 ms increments; choose models using only 60-frame full fit and separate 52-frame baseline inlier fit; report 17 heldout after selection',
    'plausible_100ms_range_displacement_m':[min(r['metric_break_displacement_m'] for r in small),max(r['metric_break_displacement_m'] for r in small)],
    'all_6000ms_range_displacement_m':[min(r['metric_break_displacement_m'] for r in clock),max(r['metric_break_displacement_m'] for r in clock)],
    'best_60_training_global_offset':min(clock,key=lambda r:r['fit_60_m']), 'best_52_training_global_offset':min(clock,key=lambda r:r['fit52_m']), 'no_clock_shift':next(r for r in clock if r['dt_ms']==0)}
with (OUT/'outdoor1_global_clock_sweep.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=list(clock[0]));w.writeheader();w.writerows(clock)
cal=cv2.FileStorage(str(DATA/'metadata/calibration.yaml'),cv2.FILE_STORAGE_READ)
rtk_offset=np.array([cal.getNode('RTK_offset').at(i).real() for i in range(3)]); left_t=cal.getNode('extrinsic').getNode('lidar_leftcamera').mat()[:3,3]; imu_lever=np.array([cal.getNode('LIDAR_IMU_T').at(i).real() for i in range(3)]);
summary['vendor_levers']={'left_cam_tx_ty_tz_m':left_t.tolist(),'RTK_offset_m':rtk_offset.tolist(),'LiDAR_IMU_T_m':imu_lever.tolist(),
    'triangle_inequality_upper_bound_for_two_endpoint_rotation_changes_m':float(2*sum(np.linalg.norm(v) for v in [left_t,rtk_offset,imu_lever])),
    'interpretation':'Bound assumes quoted translation units and stated links, without asserting frame convention or installation calibration.'}

bridge_output=[]
context=[(training_rows[idx_a],source[idx_a]),*[(row,np.fromstring(bridge_cfg[row['frame']]['camera_center_scene_unit'],sep=' ')) for row in bridge_rows], (training_rows[idx_b],source[idx_b])]
start_t=int(context[0][0]['header_ns']);start_b=int(context[0][0]['record_ns']);
c_times=np.array([int(row['header_ns']) for row,_ in context]);c_records=np.array([int(row['record_ns']) for row,_ in context]);
l=position(lt,lp,c_times);m=position(rt,metres,c_times); v=position(vt,vp,c_records);
metric_scale=transforms['FAST_LIO']['fit'][0]; x0=context[0][1]
for i,(row,x) in enumerate(context):
    bridge_output.append({'frame':row['frame'],'role':row['role'],'time_after_941_s':(c_times[i]-c_times[0])/1e9,
        'visual_displacement_from_941_m':float(metric_scale*np.linalg.norm(x-x0)), 'LIO_displacement_from_941_m':float(np.linalg.norm(l[i]-l[0])),
        'RTK_displacement_from_941_m':float(np.linalg.norm(m[i]-m[0])), 'vendor_displacement_from_941_nominal_m':float(np.linalg.norm(v[i]-v[0]))})
summary['bridge_training_pose_diagnosis']=bridge_output
(OUT/'outdoor1_timing_and_breakpoint.json').write_text(json.dumps(summary,indent=2)+'\n')
