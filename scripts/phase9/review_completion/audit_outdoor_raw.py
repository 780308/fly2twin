"""Independently read archived Outdoor1 left/right messages and their recorded identities."""
from collections import Counter
import csv
from pathlib import Path
from hashlib import sha256
import json
import struct
import tarfile
from rosbags.rosbag1 import Reader

A=Path(__file__).resolve().parent
O=A.parent/'outdoor_cpu_002'


def rows(path):
    with path.open() as f: return list(csv.DictReader(f))


def parse_header(raw):
    a,b,c,d=struct.unpack_from('<IIII',raw,0)
    return a,b*10**9+c,raw[16:16+d].decode(),16+d


def parse_jpeg(raw,offset):
    n,=struct.unpack_from('<I',raw,offset)
    end=offset+4+n
    size,=struct.unpack_from('<I',raw,end)
    assert end+4+size==len(raw)
    return raw[end+4:]


class ArchiveStream:
    def __init__(self, archive, item):
        self.archive=archive
        self.entry=item

    def exists(self):
        return self.entry.isfile()

    def open(self, mode):
        assert mode=='rb'
        return self.archive.extractfile(self.entry)

    def __str__(self):
        return self.entry.name


m=json.loads((O/'results.json').read_text())['archive']; names={'/camera_agent/img_left/compressed':'left','/camera_agent/img_right/compressed':'right'};
records=rows(O/'frame_clock_inventory.csv'); logs={(side,int(r[f'{side}_record_ns'])):r for r in records for side in names.values()}; eligible={(side,r['number']) for r in records for side in names.values() if r[f'{side}_jpeg_sha256']};
seen=Counter(); hashes=Counter(); guard=set(); heard=set();
with tarfile.open(m['archive'],'r:') as arc:
    item=arc.getmember(m['bag_member']);
    with Reader(ArchiveStream(arc,item)) as bag:
        limit=[r for key,r in logs.items()]; t0=min(a for _,a in logs); t1=max(a for _,a in logs)+1;
        for conn,record,buf in bag.messages(connections=[c for c in bag.connections if c.topic in names],start=t0,stop=t1):
            side=names[conn.topic]; row=logs.get((side,record));
            if row is None: continue
            n=row['number']; seq,device,tag,last=parse_header(buf);
            assert (seq,device,tag)==(int(row[f'{side}_sequence']),int(row[f'{side}_header_ns']),row[f'{side}_tag']); seen[side]+=1;heard.add((side,n))
            if (side,n) in eligible:
                assert sha256(parse_jpeg(buf,last)).hexdigest()==row[f'{side}_jpeg_sha256']; hashes[side]+=1
            if n=='1060':
                assert (side,n) not in eligible;guard.add(side)
    vendor=sha256(arc.extractfile(arc.getmember(m['vendor_member'])).read()).hexdigest(); assert vendor==m['vendor_member_sha256']
assert seen=={'left':181,'right':181} and len(heard)==362 and hashes=={'left':18,'right':18} and guard=={'left','right'}
(A/'outdoor_raw_independent.json').write_text(json.dumps({'archive':m['archive'],'bag_member':m['bag_member'],'raw_header_record_same':dict(seen),'selected_raw_JPEG_hash_matches':dict(hashes),'protected_1060_header_only':sorted(guard),'vendor_member_sha256':vendor},indent=2)+'\n')
