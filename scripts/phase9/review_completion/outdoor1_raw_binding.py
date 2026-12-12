from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

OUTPUT=Path(__file__).resolve().parent
WORK=OUTPUT.parents[1]
DATA=Path('/data/dongxianghong/datasets/s20/s20_core_v0.1/captures/s20_outdoor1_20260730')
HIST=WORK.parent/'s20_work/s20_gs_outdoor1'
EXTRACT=HIST/'outdoor1_input_extract_v2_20260928T125700Z'
MODEL=HIST/'outdoor1_common_input_20260929T080644Z/results'
S80=WORK/'phase4_20261208/s_ablation_01/S80/input/views.json'
RTK=WORK/'phase9_20261211/outdoor_rtk_001/fixed_trajectory.csv'
CANDIDATES=WORK.parent/'fly2twin/study/phase5/2026-12-08/P1_s20_rgb_coverage/candidate_frames.csv'
LEFT='/camera_agent/img_left/compressed'
RIGHT='/camera_agent/img_right/compressed'
TOPICS=['/camera_agent/shot_trigger','/sharevins/shot','/ssync/sync_time']


def read_csv(p):
    with p.open() as stream:
        return list(csv.DictReader(stream))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp(t):
    return t.sec*10**9+t.nanosec


def mcu(msg):
    t=datetime(msg.year,msg.month,msg.day,msg.hour,msg.minute,msg.second,tzinfo=timezone.utc)
    return int(t.timestamp())*10**9+int(msg.microsecond)*1000


def serial_header(raw):
    seq,sec,nsec,string_size=struct.unpack_from('<4I',raw)
    begin=16; end=begin+string_size
    header=str(bytes(raw[begin:end]),'utf8')
    n,=struct.unpack_from('<I',raw,end)
    end+=4+n
    size,=struct.unpack_from('<I',raw,end)
    assert end+4+size==len(raw)
    return seq,sec*10**9+nsec,header,end+4


def pct(values):
    return np.percentile(values,[0,5,50,95,100]).tolist() if values else None


rows=json.loads(S80.read_text()); train=[r for r in rows if r['split']=='train']
assert len(train)==80
bridge=[]
for row in read_csv(CANDIDATES):
    i=int(row['source_frame'])
    if 941<i<962 and row['assigned_role']=='train':
        assert row['original_role']=='train' and row['admitted']=='True'
        bridge.append({'name':f'left_{i:06d}','id':i,'split':'bridge_training_candidate','record_ns':int(row['record_ns'])})
wanted={r['name']:r for r in train+bridge}; by_record={int(r['record_ns']):r for r in wanted.values()}
assert len(by_record)==len(wanted)==86 and set(r['id'] for r in bridge)=={942,943,944,945,946,961}
rtk={r['name']:r for r in read_csv(RTK)}
ledger={}
with (EXTRACT/'frame_records.jsonl').open() as stream:
    for line in stream:
        row=json.loads(line)
        if row['frame_id'] in wanted:
            ledger[row['frame_id']]=row
assert len(ledger)==86
with np.load(MODEL/'map_0.npz') as item:
    mx,my=item['map_x'],item['map_y']
cv2.setNumThreads(2)
found={}; raw_timing=defaultdict(list)
with Reader(DATA/'windows/cal_build_01/raw.bag') as bag:
    for conn,record,raw in bag.messages(connections=[c for c in bag.connections if c.topic in (LEFT,RIGHT)]):
        seq,h,tag,start=serial_header(raw)
        raw_timing[conn.topic].append((record,seq,h,tag))
        if conn.topic!=LEFT or record not in by_record:
            continue
        row=by_record[record]; name=row['name']; hist=ledger[name]; payload=raw[start:]
        assert sha(payload)==hist['image_sha256']==sha(Path(hist['image_path']).read_bytes())
        assert (record,seq,h,tag)==(hist['record_ns'],hist['sequence'],hist['header_ns'],hist['header_frame_id'])
        jpeg=cv2.imdecode(np.frombuffer(payload,dtype='u1'),cv2.IMREAD_COLOR)
        target=Path(row.get('image',MODEL/f'{name}.png')); pixel_ref=cv2.imread(str(target),cv2.IMREAD_COLOR)
        remap=cv2.remap(jpeg,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        assert pixel_ref is not None
        error=abs(remap.astype('i2')-pixel_ref.astype('i2'))
        found[name]={'frame':name,'role':row['split'],'record_ns':record,'header_ns':h,'ROS_sequence':seq,'tag':tag,'raw_jpeg_sha256':hist['image_sha256'],
                     'pinhole_sha256':sha(target.read_bytes()),'same_pose_source_historical_record':True,
                     'recomputed_pinhole_max_rgb_diff':int(error.max()),'recomputed_pinhole_changed_pixels':int((error.max(axis=2)>0).sum()),
                     'rtk_model_split':rtk[name]['role'] if name in rtk else 'not_in_model_fit_or_holdout',
                     'rtk_fixed_pair':rtk[name]['valid_fixed'] if name in rtk else ''}
assert set(found)==set(wanted)
meta=defaultdict(list)
store=get_typestore(Stores.ROS1_NOETIC)
with Reader(DATA/'metadata/info.bag') as bag:
    conns=[c for c in bag.connections if c.topic in TOPICS]
    for conn in conns:
        store.register(get_types_from_msg(conn.msgdef.data,conn.msgtype))
    for conn,record,raw in bag.messages(connections=conns):
        meta[conn.topic].append((record,store.deserialize_ros1(raw,conn.msgtype)))
clock=defaultdict(list)
for record,msg in meta['/sharevins/shot']:
    clock[mcu(msg)].append((record,int(msg.id),int(msg.photo_num)))
right=defaultdict(list)
for record,seq,h,tag in raw_timing[RIGHT]:
    right[h].append((record,seq))
cam_shot=meta['/camera_agent/shot_trigger']; trigger_times=np.array([p[0] for p in cam_shot]);
for row in found.values():
    t=row['header_ns']; b=row['record_ns']; exact=set(clock[t]); right_exact=set(right[t]);
    a=int(np.argmin(abs(trigger_times-b))); trigger_t,event=cam_shot[a];
    row['mcu_exact_match_count']=len(exact);row['right_exact_same_header_match_count']=len(right_exact)
    if len(exact)==1:
        mcu_record,*_=next(iter(exact)); row['linux_bag_minus_match_mcu_ms']=(b-mcu_record)/1e6
    else:
        row['linux_bag_minus_match_mcu_ms']=''
    row['nearest_bag_shot_msg_offset_ms']=(b-trigger_t)/1e6
    row['nearest_bag_shot_mode']=int(event.shutter_mode)
ordered=sorted(found.values(), key=lambda x:x['record_ns'])
with (OUTPUT/'outdoor1_raw_frame_identity.csv').open('w',newline='') as f:
    write=csv.DictWriter(f,fieldnames=list(ordered[0]));write.writeheader();write.writerows(ordered)
left=raw_timing[LEFT]; ll={a[1]:a for a in left}; s0,s1=(found[f'left_{i:06d}'] for i in [941,962]); between=[ll[i] for i in range(s0['ROS_sequence'],s1['ROS_sequence']+1) if i in ll];
assert len(between)==22
sync=[]
for record,m in meta['/ssync/sync_time']:
    if left[0][0]<=record<=left[-1][0]:
        sync.append({'record_ns':record,'sync_ns':stamp(m.sync_time),'rtk_ns':stamp(m.rtk_time),'linux_pps_ns':stamp(m.pps_time)})
conds=lambda rows: {'frames':len(rows),'jpeg_and_meta_identity_verified':len(rows),
    'pinhole_pixels_equal':sum(r['recomputed_pinhole_max_rgb_diff']==0 for r in rows),
    'max_pinhole_RGB_error':max(r['recomputed_pinhole_max_rgb_diff'] for r in rows),
    'mcu_unique_exact_header_matches':sum(r['mcu_exact_match_count']==1 for r in rows),
    'right_unique_exact_header_matches':sum(r['right_exact_same_header_match_count']==1 for r in rows),
    'cam_bag_minus_mcu_record_ms_min_p05_p50_p95_max':pct([r['linux_bag_minus_match_mcu_ms'] for r in rows if r['linux_bag_minus_match_mcu_ms']!='']),
    'clock_reference_notes':'Shared Header or MCU event alignment establishes message association, independent physical exposure time was not measured.'}
report={'input_training_membership':'80 S80 train and six previously admitted training-side bridge candidates; no protected guard/eval images decoded',
        'all_S80_training':conds([r for r in ordered if r['role']=='train']),
        'S80_final_sensor_holdout_17_all_training_rgb':conds([r for r in ordered if r['rtk_model_split']=='holdout' and r['rtk_fixed_pair']=='True']),
        'training_bridge':conds([r for r in ordered if r['role']=='bridge_training_candidate']),
        'bag_interruption_diagnostics':{'sequence_gap':s1['ROS_sequence']-s0['ROS_sequence'],'observed_left_headers_including_endpoints':len(between),
            'duration_device_s':(s1['header_ns']-s0['header_ns'])/1e9,'duration_linux_bag_s':(s1['record_ns']-s0['record_ns'])/1e9,
            'consecutive_device_gap_s':pct([((b[2]-a[2])/1e9) for a,b in zip(between,between[1:])]),
            'consecutive_linux_bag_gap_s':pct([((b[0]-a[0])/1e9) for a,b in zip(between,between[1:])])},
        'all_left_messages':len(left),'all_right_messages':len(raw_timing[RIGHT]),
        'metadata_topic_counts':{k:len(v) for k,v in meta.items()}, 'sync_messages_in_B01':len(sync),
        'sync_minus_rtk_ns_in_B01':pct([r['sync_ns']-r['rtk_ns'] for r in sync]),
        'exact_mcu_match_physical_exposure_guaranteed':False}
(OUTPUT/'outdoor1_raw_binding_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(OUTPUT/'outdoor1_left_right_time_ledger.npz',left=np.array([p[:3] for p in left],dtype='i8'),right=np.array([p[:3] for p in raw_timing[RIGHT]],dtype='i8'))
