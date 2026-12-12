"""Independently bind score-side floor9 exposure and LiDAR inventories to original ROS records."""
from collections import Counter
import csv
from pathlib import Path
import hashlib
import json
import struct
from rosbags.rosbag1 import Reader

A=Path(__file__).resolve().parent
F=A.parent/'floor9_003'
TOPICS={'/camera_agent/img_left/compressed':'left','/camera_agent/img_right/compressed':'right','/usb_cam/image_raw/compressed':'cam0','/livox/lidar':'lidar'}

def rows(path):
    with path.open() as f: return list(csv.DictReader(f))

def header(raw):
    seq,ks,ns,n=struct.unpack_from('<IIII',raw,0)
    return seq,ks*10**9+ns, raw[16:16+n].decode(),16+n

def bytesig(raw):return hashlib.sha256(raw).hexdigest()

result={}
for w in ('high','low'):
    target=F/w; freeze=json.loads((target/'capture_receipt.json').read_text()); bag,meta=(next(Path(p) for p in freeze['input_sha256'] if p.endswith(name)) for name in ('/raw.bag','/info.bag'));
    ledger=rows(target/'frame_binding.csv'); scans=rows(target/'packets.csv');
    camera={side:{int(r['stereo_sequence'] if side!='cam0' else r['cam0_sequence']):r for r in ledger} for side in ('left','right','cam0')}; lidar={int(r['sequence']):r for r in scans}; seen=Counter(); metadata={int(r['trigger_sequence']):r for r in ledger}
    with Reader(bag) as records:
        for conn,rec,data in records.messages(connections=[c for c in records.connections if c.topic in TOPICS]):
            seq,device,idend,offset=header(data); side=TOPICS[conn.topic]
            if side=='lidar':
                if seq not in lidar: continue
                f=lidar[seq]; timebase,points,mem=struct.unpack_from('<QI4xI',data,offset)
                assert mem==points==int(f['raw_points']) and rec==int(f['record_ns']) and device==int(f['header_ns']) and timebase==int(f['timebase_ns'])
                seen[side]+=1
            else:
                if seq not in camera[side]: continue
                f=camera[side][seq]; assert device==int(f[f'{side}_device_ns']) and rec==int(f[f'{side}_record_ns'])
                if side!='cam0':
                    fmt,=struct.unpack_from('<I',data,offset); start=offset+4+fmt; size,=struct.unpack_from('<I',data,start)
                    assert start+4+size==len(data) and bytesig(data[start+4:])==f[f'{side}_sha256'] and idend==f['stereo_frame_id']
                else: assert idend==f['cam0_frame_id']
                seen[side]+=1
    with Reader(meta) as records:
        for c,rec,data in records.messages(connections=[c for c in records.connections if c.topic=='/camera_agent/shot_trigger']):
            seq,device,idend,offset=header(data)
            if seq not in metadata: continue
            r=metadata[seq]; assert rec==int(r['trigger_record_ns']) and device==int(r['trigger_header_ns']); seen['trigger']+=1
    assert seen=={'left':45,'right':45,'cam0':45,'lidar':900,'trigger':45},seen
    result[w]={'raw_file':str(bag),'metadata_file':str(meta),'matched_raw_records':dict(seen),'hash_means':'stereo JPEG SHA-256, topic/header/record for all, Livox header/timebase/count'}
(A/'floor9_raw_independent.json').write_text(json.dumps(result,indent=2)+'\n')
