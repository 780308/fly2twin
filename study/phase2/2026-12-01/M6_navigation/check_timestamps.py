"""Compare recorded RGB header times with the development pose stream."""
import bisect
import json
from pathlib import Path
import sys

import rosbag
import numpy as np

window = Path(sys.argv[1]).resolve()
pose_times = np.loadtxt(window / "frame_pose.txt")[:, 0]
assert np.all(np.diff(pose_times) > 0)
topic = "/usb_cam/image_raw/compressed"
with rosbag.Bag(str(window / "raw.bag")) as bag:
    times = np.array([(msg.header.stamp.to_sec(), t.to_sec()) for _, msg, t in bag.read_messages(topics=[topic])])


def check(rgb_times):
    assert np.all(np.diff(rgb_times) > 0)
    inside = rgb_times[(rgb_times >= pose_times[0]) & (rgb_times <= pose_times[-1])]
    gap = []
    distance = []
    for timestamp in inside:
        right = bisect.bisect_left(pose_times, timestamp)
        left = max(0, right - 1)
        gap.append(pose_times[right] - pose_times[left])
        distance.append(min(timestamp - pose_times[left], pose_times[right] - timestamp))
    return dict(first_s=rgb_times[0], last_s=rgb_times[-1], inside=len(inside), outside=len(rgb_times)-len(inside),
                gap_p50_p95_max_s=np.percentile(gap, [50, 95, 100]).tolist() if gap else None,
                nearest_p50_p95_max_s=np.percentile(distance, [50, 95, 100]).tolist() if distance else None)


print(json.dumps(dict(window=str(window), topic=topic, rgb=len(times), poses=len(pose_times),
                      pose_range_s=[pose_times[0], pose_times[-1]], header=check(times[:, 0]),
                      bag_record=check(times[:, 1])), indent=2))
