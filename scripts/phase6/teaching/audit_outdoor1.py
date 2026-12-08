"""Inventory outdoor1 indexed sensor records and their persisted timestamps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


TOPICS = {
    "/camera_agent/img_left/compressed": "left_RGB",
    "/camera_agent/img_right/compressed": "right_RGB",
    "/usb_cam/image_raw/compressed": "middle",
    "/livox/lidar": "LiDAR",
    "/livox/imu": "IMU",
}


def read_window(path):
    store = get_typestore(Stores.ROS1_NOETIC)
    with Reader(path) as reader:
        selected = [c for c in reader.connections if c.topic in TOPICS]
        if sorted(c.topic for c in selected) != sorted(TOPICS):
            raise ValueError(f"Missing topic or duplicate connection in {path}")
        tracks = {c.topic: [] for c in selected}
        decoded = {}
        for connection, recorded_ns, raw in reader.messages(connections=selected):
            topic = connection.topic
            sequence, sec, ns, frame_size = struct.unpack_from("<IIII", raw)
            frame_end = 16 + frame_size
            header_ns = sec * 10**9 + ns
            stamp_offset = ""
            if topic == "/livox/lidar":
                stamp_offset = struct.unpack_from("<Q", raw, frame_end)[0] - header_ns
            tracks[topic].append((recorded_ns, header_ns, stamp_offset))
            if topic in decoded:
                continue
            shape = ""
            if topic.endswith("/compressed"):
                msg = store.deserialize_ros1(raw, connection.msgtype)
                raster = cv2.imdecode(msg.data.view("u1"), cv2.IMREAD_COLOR)
                if raster is None:
                    raise ValueError(f"JPEG decode failed for {path} {topic}")
                shape = f"{raster.shape[1]}x{raster.shape[0]}x{raster.shape[2]}"
            decoded[topic] = (bytes(raw[16:frame_end]).decode(), sequence, shape)
        for connection in selected:
            topic = connection.topic
            record, header, offsets = map(list, zip(*tracks[topic]))
            frame, seq, shape = decoded[topic]
            gap = np.diff(header)
            if len(header) != connection.msgcount:
                raise ValueError(f"Index count mismatch for {path} {topic}")
            yield dict(window=path.parent.name, path=str(path), sensor=TOPICS[topic], topic=topic,
                       msgtype=connection.msgtype, msg_md5=connection.digest, frame_id=frame,
                       first_sequence=seq, messages=len(header), sample_decode_shape_w_h_c=shape,
                       recording_first_ns=record[0], recording_last_ns=record[-1],
                       header_first_ns=header[0], header_last_ns=header[-1],
                       duplicates_adjacent_header=int((gap == 0).sum()),
                       backward_header=int((gap < 0).sum()), max_header_gap_ns=int(gap.max()),
                       median_record_minus_header_ns=sorted(np.asarray(record) - np.asarray(header))[len(record)//2],
                       lidar_timebase_minus_header_abs_max_ns=(max(map(abs, offsets)) if topic == "/livox/lidar" else ""))



def verify_visual_overlap(capture, phase4_manifest, phase5_candidates, lio_manifest):
    """Compare record intervals and verify the admitted JPEG byte identities."""
    with phase4_manifest.open() as stream:
        visual = list(csv.DictReader(stream))
    with phase5_candidates.open() as stream:
        selected = [r for r in csv.DictReader(stream) if r["status"] == "selected"]
    store = get_typestore(Stores.ROS1_NOETIC)
    windows, verified = {}, []
    splits = sorted({row["split"] for row in visual})

    def overlap(begin, end):
        return {split: sum(r["split"] == split and begin <= int(r["record_ns"]) < end for r in visual)
                for split in splits}

    for path in sorted(capture.glob("windows/cal_build_*/raw.bag")):
        with Reader(path) as reader:
            begin, end = reader.start_time, reader.end_time
            windows[path.parent.name] = dict(record_interval_ns=[begin, end], visual_overlap=overlap(begin, end))
            topic = [c for c in reader.connections if c.topic == "/camera_agent/img_left/compressed"]
            for row in selected:
                ns = int(row["record_ns"])
                if not begin <= ns < end:
                    continue
                [(connection, _, raw)] = reader.messages(connections=topic, start=ns, stop=ns + 1)
                msg = store.deserialize_ros1(raw, connection.msgtype)
                digest = hashlib.sha256(msg.data).hexdigest()
                header = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
                assert (header, msg.header.seq, digest) == (int(row["header_ns"]), int(row["ros_sequence"]),
                                                          row["source_rgb_sha256"])
                verified.append(dict(window=path.parent.name, frame=int(row["source_frame"]), record_ns=ns,
                                     header_ns=header, sequence=msg.header.seq, jpeg_sha256=digest))
    assert len(verified) == len(selected)
    begin, end = json.loads(lio_manifest.read_text())["record_interval_ns"]
    return dict(phase4_frame_manifest=str(phase4_manifest), phase5_candidates=str(phase5_candidates),
                build_windows=windows, phase5_added_visual_exact_matches=verified,
                historical_validation_L=dict(record_interval_ns=[begin, end], visual_overlap=overlap(begin, end),
                                             source=str(lio_manifest)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visual-overlap", type=Path, nargs=4, metavar="PATH",
                        help="Phase IV frame manifest, Phase V candidate CSV, historical L run manifest, output JSON")
    args = parser.parse_args()
    rows = [row for path in sorted(args.capture.glob("windows/cal_build_*/raw.bag")) for row in read_window(path)]
    if len(rows) != 15:
        raise ValueError("Expected three frozen CAL_BUILD windows")
    calibration = (args.capture / "metadata/calibration.yaml").read_bytes()
    print(f"calibration sha256 {hashlib.sha256(calibration).hexdigest()}")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.visual_overlap:
        phase4, phase5, lio, output = args.visual_overlap
        receipt = verify_visual_overlap(args.capture, phase4, phase5, lio)
        output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
