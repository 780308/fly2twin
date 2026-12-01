"""Exercise ROS odometry interpolation and rolling-window sizing on S20 recordings."""
import argparse
from bisect import bisect_left
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rosbag
from drone3d_reconstruction_core.continuous_session import ContinuousSession
from drone3d_reconstruction_core.frame_pool import FramePool, FramePoolEntry
from drone3d_reconstruction_core.odometry_interpolation import interpolate_payload
from recon.depth.backends import plan_windows


def timestamp(ns):
    seconds, nanos = divmod(ns, 1_000_000_000)
    return dict(sec=seconds, nsec=nanos)


def payload(msg):
    pose = msg.pose.pose
    return dict(header=dict(frame_id=msg.header.frame_id, stamp=timestamp(msg.header.stamp.to_nsec())),
                child_frame_id=msg.child_frame_id,
                pose=dict(position={axis: getattr(pose.position, axis) for axis in 'xyz'},
                          orientation={axis: getattr(pose.orientation, axis) for axis in 'xyzw'}))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def replay(bag_path, lio_path, output):
    output.mkdir()
    with rosbag.Bag(str(lio_path)) as bag:
        odometry = [msg for _, msg, _ in bag.read_messages(topics=['/Odometry'])]
    times = [msg.header.stamp.to_nsec() for msg in odometry]
    assert np.all(np.diff(times) > 0)
    accepted, rows = [], []
    with rosbag.Bag(str(bag_path)) as bag:
        for idx, (_, msg, record_time) in enumerate(bag.read_messages(topics=['/usb_cam/image_raw/compressed'])):
            t = msg.header.stamp.to_nsec()
            right = bisect_left(times, t)
            row = dict(index=idx, header_ns=t, record_ns=record_time.to_nsec(), accepted=False,
                       bracket_ms=None, fraction=None, compressed_sha256=hashlib.sha256(msg.data).hexdigest())
            if 0 < right < len(times):
                try:
                    interp = interpolate_payload(payload(odometry[right-1]), payload(odometry[right]), timestamp(t), 500.)
                except ValueError as exc:
                    row['reason'] = str(exc)
                else:
                    row.update(accepted=True, bracket_ms=interp['interpolation']['bracket_gap_ms'],
                               fraction=interp['interpolation']['fraction'], reason='within_bracket')
                    accepted.append((idx, t, interp['pose']))
            else:
                row['reason'] = 'outside_odometry_range'
            rows.append(row)
    with (output/'brackets.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    # Uniform selection by index among bracketed observations. Frame identities bind to the source bag.
    sample = [accepted[int(i)] for i in np.linspace(0, len(accepted)-1, 110)]
    ids = [idx for idx, _, _ in sample]
    pool = FramePool((output/'pool').resolve())
    session = SimpleNamespace(_frame_pool=lambda: pool)
    record = SimpleNamespace(effective=SimpleNamespace(window_frames=40, overlap_frames=5))
    online = []
    offset = 0
    while offset < len(sample):
        need = ContinuousSession._capture_goal_frames(session, record)
        entries = sample[offset:offset + need]
        assert len(entries) == need
        indices = [e.global_index for e in pool.entries[-5:]]
        for fid, t, pose in entries:
            pool.entries.append(FramePoolEntry(fid,len(online),fid,'',t//10**9,t%10**9,True,
                 tuple(pose['position'].values()), odom_orientation=tuple(pose['orientation'].values())))
        indices += [e[0] for e in entries]
        online.append(indices)
        offset += need
    expected = plan_windows(ids, first=40, new=35, overlap=5)
    assert online == [w['idx'] for w in expected]
    np.savez(output/'query_poses.npz', indices=ids, stamp_ns=[r[1] for r in sample],
             xyz=[list(r[2]['position'].values()) for r in sample],
             quaternion_xyzw=[list(r[2]['orientation'].values()) for r in sample])
    result = dict(bag=str(bag_path), bag_sha256=sha(bag_path), lio_bag=str(lio_path), lio_bag_sha256=sha(lio_path),
                  observations=len(rows), odometry=len(times), bracketed=len(accepted), selected=ids,
                  bracket_p50_p95_max_ms=np.percentile([r['bracket_ms'] for r in rows if r['accepted']],[50,95,100]).tolist(),
                  online=online, offline40=plan_windows(ids,first=40,new=30,overlap=10),
                  truck16=plan_windows(ids,first=16,new=12,overlap=4), max_bracket_ms=500,
                  backend='Recorded LIO and camera messages; CPU interpolation and rolling-window membership only',
                  frame_authority='FAST-LIO B conditional body pose on its device clock; RGB exposure synchronization unverified')
    (output/'replay.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('bag','lio','out'):
        ap.add_argument(name, type=Path)
    args=ap.parse_args()
    replay(args.bag,args.lio,args.out)
