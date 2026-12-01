"""Freeze 600 continuous CAL_DEV camera samples and separate fitting from held-out images."""

import argparse
import csv
from pathlib import Path
import json
import re
import struct

import cv2
import numpy as np
from rosbags.rosbag1 import Reader


TOPIC = "/usb_cam/image_raw/compressed"


def opencv_matrix(path, key, shape):
    text = path.read_text()
    match = re.search(rf"^[ ]*{key}: !!opencv-matrix\s+rows: \d+\s+cols: \d+\s+dt: d\s+data: \[([^\]]+)\]",
                      text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Missing camera calibration key {key}")
    return np.fromstring(match.group(1), sep=",").reshape(shape)


def main(bag, calib, out):
    cv2.setNumThreads(2)
    photos = out / "images"
    photos.mkdir(exist_ok=False, parents=True)
    K = opencv_matrix(calib, "camera_matrix", (3, 3))
    distortion = opencv_matrix(calib, "distortion_coefficients", (5,))
    extrinsic = opencv_matrix(calib, "lidar_middlecamera", (4, 4))
    size = (640, 480)
    camera, _ = cv2.getOptimalNewCameraMatrix(K, distortion, size, 0., size)
    maps = cv2.initUndistortRectifyMap(K, distortion, None, camera, size, cv2.CV_32FC1)
    rows = []
    with Reader(bag) as reader:
        connection = [connection for connection in reader.connections if connection.topic == TOPIC]
        for index, (_, record_ns, raw) in enumerate(reader.messages(connections=connection)):
            if index % 3:
                continue
            sequence, sec, ns, frame_size = struct.unpack_from("<IIII", raw)
            header_end = 16 + frame_size
            encoding_size = struct.unpack_from("<I", raw, header_end)[0]
            payload_start = header_end + encoding_size + 8
            assert struct.unpack_from("<I", raw, payload_start - 4)[0] + payload_start == len(raw)
            image = cv2.imdecode(np.frombuffer(raw[payload_start:], dtype=np.uint8), cv2.IMREAD_COLOR)
            if image.shape[:2] != size[::-1]:
                raise ValueError(f"Unexpected camera resolution {image.shape}")
            image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
            entry = len(rows)
            name = f"{entry:06d}.jpg"
            assert cv2.imwrite(str(photos / name), image, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            rows.append(dict(image=name, sequence=sequence, raw_rgb_index=index,
                             header_ns=sec * 10**9 + ns, record_ns=record_ns,
                             clock_fit=entry < 420, spatial_fit=entry % 5 != 2,
                             blur_laplacian=float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                                              cv2.CV_32F).var())))
    assert len(rows) == 600
    with (out / "frames.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "camera.json").write_text(json.dumps(dict(K_pinhole=camera.tolist(), K_recorded=K.tolist(),
                                                       distortion=distortion.tolist(), dimensions=size,
                                                       vendor_middle_matrix=extrinsic.tolist(),
                                                       bag=str(bag.resolve()), camera_topic=TOPIC,
                                                       calibration=str(calib.resolve()), count=len(rows)), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("calib", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.bag, args.calib, args.out)
