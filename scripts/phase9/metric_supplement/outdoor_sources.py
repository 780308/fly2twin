"""Read the original Outdoor1 bag member, the immutable SfM DB and fixed tracks."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sqlite3
import struct
import tarfile

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from scipy.spatial.transform import Rotation, Slerp

from common import CAPTURES, OUT_SOURCE, PHASE9, PREP, RAW_MANIFEST, REPO, SFM, VIEWS, stamp

DATA = CAPTURES / "s20_outdoor1_20260730"
WINDOW = DATA / "windows/cal_build_01"
ARCHIVE = Path("/data/jiangpeiyu/data/s20_realworld/室外1（原始数据）.tar")
MEMBER_PREFIX = "2026-07-30_14-30-39_3DGS/"
BAG_MEMBER = MEMBER_PREFIX + "all_2026-07-30-14-31-05.bag"
VENDOR_MEMBER = MEMBER_PREFIX + "frame_pose.txt"
BUNDLE = PREP / "results/bundle.json"
EVALUATION = PREP.parent / "localization/results"
EVAL_POSES = EVALUATION / "evaluation_poses.json"
EVAL_DB = EVALUATION / "evaluation.db"
VIRTUAL_MAP = PREP / "results/map_0.npz"
LIO_DIR = PHASE9 / "outdoor_lio_001/records"
LIO_BAG = LIO_DIR / "consumer_topics.bag"
CAL = DATA / "metadata/calibration.yaml"
INFO = DATA / "metadata/info.bag"
CANDIDATES = REPO / "study/phase5/2026-12-08/P1_s20_rgb_coverage/candidate_frames.csv"
OLD_RTK = PHASE9 / "outdoor_rtk_001/fixed_trajectory.csv"
REVIEW = PHASE9.parent / "phase9_completion_20261211/review_001"
LEFT = "/camera_agent/img_left/compressed"
RIGHT = "/camera_agent/img_right/compressed"
PVT = "/rtk_agent/pvtsln_sync"
LIDAR = "/livox/lidar"
ODOM = "/Odometry"
LIVOX_POINT = np.dtype([
    ("offset", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("reflectivity", "u1"), ("tag", "u1"), ("line", "u1"),
])
OBS = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
COLMAP_PAIR_MAX = 2147483647


class MemberPath:
    """Pass a seekable archive member to the indexed ROS bag reader."""

    def __init__(self, tar, name):
        self.tar = tar
        self.member = tar.getmember(name)

    def exists(self):
        return self.member.isfile()

    def open(self, mode):
        if mode != "rb":
            raise ValueError(mode)
        return self.tar.extractfile(self.member)

    def __str__(self):
        return f"{ARCHIVE}:{self.member.name}"


def filename(number, side="left"):
    return f"{side}_{number:06d}"


def read_index():
    return {
        (row["camera"], int(row["frame_id"].split("_")[1])): row
        for row in map(json.loads, RAW_MANIFEST.read_text().splitlines())
        if 900 <= int(row["frame_id"].split("_")[1]) <= 1080
    }


def registrar(reader, topics):
    chosen = [c for c in reader.connections if c.topic in topics]
    store = get_typestore(Stores.ROS1_NOETIC)
    for conn in chosen:
        store.register(get_types_from_msg(conn.msgdef.data, conn.msgtype))
    return chosen, store


def basic_header(buf):
    seq, sec, nsec, chars = struct.unpack_from("<4I", buf)
    end = 16 + chars
    return seq, sec * 10**9 + nsec, bytes(buf[16:end]).decode(), end


def jpeg_payload(buf, start):
    chars, = struct.unpack_from("<I", buf, start)
    at = start + 4 + chars
    size, = struct.unpack_from("<I", buf, at)
    if at + 4 + size != len(buf):
        raise ValueError("invalid JPEG payload size")
    return buf[at + 4:]


def unpack_cloud(buf, start):
    base, count, size = struct.unpack_from("<QI4xI", buf, start)
    at = start + 20
    if count != size or at + size * LIVOX_POINT.itemsize != len(buf):
        raise ValueError("invalid Livox CustomMsg data length")
    return base, np.frombuffer(buf, dtype=LIVOX_POINT, offset=at, count=size)


def local_metres(llh, origin):
    lat, lon, height = llh.T
    lat0, lon0, height0 = origin
    phi = np.deg2rad(lat0)
    e2 = 0.0066943799901413165
    earth = 6378137.0
    den = 1 - e2 * np.sin(phi)**2
    return np.stack([
        np.deg2rad(lon - lon0) * (earth / np.sqrt(den) + height0) * np.cos(phi),
        np.deg2rad(lat - lat0) * (earth * (1 - e2) / den**1.5 + height0),
        height - height0,
    ], axis=1)


def read_archive(index, image_scores, scan_times, out):
    bounds = [r["record_ns"] for r in index.values()]
    by_record = {r["record_ns"]: r for r in index.values()}
    target_times = np.array(sorted(scan_times.values()), dtype=np.int64)
    camera, rtk, scans, thumbnails = {}, [], {}, {}
    bridges = out / "frames"
    bridges.mkdir()
    with np.load(VIRTUAL_MAP) as item:
        mx, my = item["map_x"], item["map_y"]
    with tarfile.open(ARCHIVE, "r:") as tar:
        bag_path = MemberPath(tar, BAG_MEMBER)
        vendor_bytes = tar.extractfile(VENDOR_MEMBER).read()
        with Reader(bag_path) as reader:
            conns, store = registrar(reader, {LEFT, RIGHT, PVT, LIDAR})
            for conn, record, data in reader.messages(
                connections=conns, start=min(bounds) - 10**9, stop=max(bounds) + 10**9
            ):
                seq, hdr, tag, offset = basic_header(data)
                if conn.topic in (LEFT, RIGHT):
                    side = "left" if conn.topic == LEFT else "right"
                    indexed = by_record.get(record)
                    if indexed is None or indexed["camera"] != side:
                        continue
                    number = int(indexed["frame_id"].split("_")[1])
                    same = (seq, hdr, tag) == (
                        indexed["sequence"], indexed["header_ns"], indexed["header_frame_id"]
                    )
                    payload_match, thumb, pinhole_path, pinhole_delta = None, None, None, None
                    if number in image_scores:
                        payload = jpeg_payload(data, offset)
                        payload_match = hashlib.sha256(payload).hexdigest() == indexed["image_sha256"]
                        flag = cv2.IMREAD_COLOR if side == "left" else cv2.IMREAD_REDUCED_COLOR_8
                        img = cv2.imdecode(np.frombuffer(payload, dtype="u1"), flag)
                        if img is None or not payload_match:
                            raise ValueError(f"invalid original JPEG binding for {indexed['frame_id']}")
                        thumb = bridges / f"{indexed['frame_id']}.webp"
                        preview = cv2.resize(img, (438, 584), interpolation=cv2.INTER_AREA) if side=="left" else img
                        cv2.imwrite(str(thumb), preview, [cv2.IMWRITE_WEBP_QUALITY, 84])
                        thumbnails[side, number] = thumb
                        if side == "left":
                            pinhole = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                            pinhole_path = bridges/f"pinhole_{number:04d}.webp"
                            cv2.imwrite(str(pinhole_path), pinhole, [cv2.IMWRITE_WEBP_QUALITY, 87])
                            historical = PREP/"results"/f"{indexed['frame_id']}.png"
                            if historical.is_file():
                                ref = cv2.imread(str(historical))
                                pinhole_delta = int(np.max(np.abs(pinhole.astype("i2")-ref.astype("i2"))))
                    camera[side, number] = {
                        "number": number, "side": side, "record_ns": record,
                        "header_ns": hdr, "sequence": seq, "tag": tag, "index_metadata_match": same,
                        "jpeg_sha256": indexed["image_sha256"] if number in image_scores else None,
                        "jpeg_index_match": payload_match,
                        "thumb": str(thumb.relative_to(out)) if thumb else None,
                        "recomputed_pinhole": str(pinhole_path.relative_to(out)) if pinhole_path else None,
                        "historical_pinhole_max_rgb_diff": pinhole_delta,
                    }
                elif conn.topic == PVT:
                    msg = store.deserialize_ros1(data, conn.msgtype)
                    rtk.append((hdr, msg.bestpos_type.type, msg.bestpos_lat,
                                msg.bestpos_lon, msg.bestpos_hgt,
                                msg.bestpos_latstd, msg.bestpos_lonstd, msg.bestpos_hgtstd))
                elif len(target_times) and np.min(np.abs(target_times - hdr)) <= 400_000_000:
                    base, points = unpack_cloud(data, offset)
                    scans[hdr] = (seq, base, points.copy())
        origin = {"archive": str(ARCHIVE), "archive_bytes": ARCHIVE.stat().st_size,
                  "bag_member": BAG_MEMBER, "bag_bytes": bag_path.member.size,
                  "bag_offset_data": bag_path.member.offset_data,
                  "vendor_member": VENDOR_MEMBER,
                  "vendor_member_sha256": hashlib.sha256(vendor_bytes).hexdigest(),
                  "raw_topics": {c.topic: c.msgcount for c in conns}}
    return camera, sorted(rtk), scans, vendor_bytes, thumbnails, origin


def read_metadata():
    events = defaultdict(list)
    topics = {"/sharevins/shot", "/camera_agent/shot_trigger", "/ssync/sync_time"}
    with Reader(INFO) as reader:
        conns, store = registrar(reader, topics)
        for conn, record, data in reader.messages(connections=conns):
            msg = store.deserialize_ros1(data, conn.msgtype)
            if conn.topic.endswith("/shot"):
                utc = datetime(msg.year, msg.month, msg.day, msg.hour, msg.minute,
                               msg.second, tzinfo=timezone.utc)
                ns = int(utc.timestamp()) * 10**9 + int(msg.microsecond) * 1000
                event = (ns, record, msg.id, msg.photo_num)
            elif conn.topic.endswith("/shot_trigger"):
                event = (record, stamp(msg), msg.shutter_mode, msg.img_view)
            else:
                def ns(t):
                    return t.sec * 10**9 + t.nanosec
                event = (ns(msg.sync_time), ns(msg.rtk_time), ns(msg.pps_time), record)
            events[conn.topic].append(event)
    return {topic: np.array(sorted(rows), dtype=np.int64) for topic, rows in events.items()}


def read_lio():
    rows = []
    with Reader(LIO_BAG) as reader:
        conns, store = registrar(reader, {ODOM})
        for conn, _, data in reader.messages(connections=conns):
            msg = store.deserialize_ros1(data, conn.msgtype)
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            rows.append((stamp(msg), (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))
    time, p, q = zip(*sorted(rows))
    return np.array(time), np.array(p), Rotation.from_quat(q)


def read_vendor(contents):
    values = [line.split() for line in contents.decode().splitlines()
              if line.strip() and not line.startswith("#")]
    data = {}
    for row in values:
        whole, frac = row[0].split(".")
        data[int(whole)*10**9 + int(frac.ljust(9, "0"))] = np.array(row[1:8], dtype=float)
    times = np.array(sorted(data))
    pose = np.stack([data[t] for t in times])
    return times, pose[:, :3], Rotation.from_quat(pose[:, 3:])


def sample_pose(trajectory, queries, maximum_gap):
    t, p, r = trajectory
    j = np.searchsorted(t, queries, side="right").clip(1, len(t)-1)
    valid = (t[j-1] <= queries) & (queries <= t[j]) & (t[j]-t[j-1] <= maximum_gap)
    q = queries.clip(t[0], t[-1])
    p = np.column_stack([np.interp(q-t[0], t-t[0], values) for values in p.T])
    r = Slerp((t-t[0])*1e-9, r)((q-t[0])*1e-9).as_matrix()
    return make_pose(r, p), valid, (t[j]-t[j-1])*1e-6


def make_pose(r, p):
    matrices = np.tile(np.eye(4), np.asarray(r).shape[:-2] + (1, 1))
    matrices[..., :3, :3], matrices[..., :3, 3] = r, p
    return matrices


def read_extrinsics():
    fs = cv2.FileStorage(str(CAL), cv2.FILE_STORAGE_READ)
    camera_lidar = fs.getNode("extrinsic").getNode("lidar_leftcamera").mat()
    camera_lidar[:3, :3] = Rotation.from_matrix(camera_lidar[:3, :3]).as_matrix()
    r = fs.getNode("LIDAR_IMU_R").mat()
    t = fs.getNode("LIDAR_IMU_T")
    lidar_imu = make_pose(r, np.array([t.at(i).real() for i in range(3)]))
    intrinsics = fs.getNode("intrinsic").getNode("fisheye_left").getNode("projection_parameters")
    poly = {k: intrinsics.getNode(k).real() for k in [
        "k2", "k3", "k4", "k5", "k6", "k7", "p1", "p2", "A11", "A12", "A22", "u0", "v0", "maxIncidentAngle", "isFast"
    ]}
    fs.release()
    with open(LIO_DIR / "resolved_params.yaml") as stream:
        import yaml
        mapping = yaml.safe_load(stream)["mapping"]
    assert not mapping["extrinsic_est_en"]
    assert np.allclose(lidar_imu[:3, :3], np.reshape(mapping["extrinsic_R"], (3, 3)))
    assert np.allclose(lidar_imu[:3, 3], mapping["extrinsic_T"])
    return camera_lidar, lidar_imu, poly


def read_model(index, observations):
    bundle = json.loads(BUNDLE.read_text())
    rows = {r["source_image_name"]: r for r in bundle["cameras"]}
    normal = bundle["normalization"]
    images = {}
    with (SFM / "sparse/images.bin").open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        for _ in range(size):
            pose = struct.unpack("<i7di", stream.read(64))
            parts = bytearray()
            while (b := stream.read(1)) != b"\0":
                if b == b"":
                    raise EOFError("missing COLMAP image name terminator")
                parts.extend(b)
            name = parts.decode()
            count, = struct.unpack("<Q", stream.read(8))
            side, number = Path(name).stem.split("_")
            key = side, int(number)
            if key not in index:
                stream.seek(count * OBS.itemsize, 1)
                continue
            row = rows[name]
            q = np.array(pose[1:5])
            rot = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            c = -rot.T @ np.array(pose[5:8])
            w2c_rot = np.asarray(row["w2c_R"])
            w2c_t = np.asarray(row["w2c_t"])
            normalized = (c - normal["center"]) / normal["radius"]
            if (not np.allclose(normalized, row["camera_center"], atol=1e-8)
                or not np.allclose(w2c_rot, rot, atol=1e-8)
                or not np.allclose(-w2c_rot.T @ w2c_t, normalized, atol=1e-8)):
                raise ValueError(f"model/normalized camera disagreement {name}")
            if key[1] in observations:
                all_obs = np.frombuffer(stream.read(count * OBS.itemsize), dtype=OBS)
                obs = all_obs
                obs = obs[obs["pid"] >= 0]
                order = np.argsort(obs["pid"])
                obs = obs[order]
            else:
                stream.seek(count * OBS.itemsize, 1)
                obs = np.empty(0, dtype=OBS)
                all_obs = obs
            images[key] = {
                "image_id": pose[0], "camera_id": pose[-1], "pose": make_pose(rot.T, normalized),
                "obs": obs, "manifest_sha": row["source_rgb"]["sha256"],
                "virtual_K": np.asarray(row["K_index"]), "pinhole": row["rgb"]["path"],
                "all_obs": all_obs, "provenance": "historic_COLMAP_registered",
            }
    n = len(index.keys() & images.keys())
    for row in json.loads(VIEWS.read_text()):
        key = "left", row["id"]
        if key in images:
            np.testing.assert_allclose(images[key]["pose"], row["c2w"], atol=1e-8)
    return images, normal, n


def read_legacy_eval(db, db_ids, index, images, normalization, expected):
    """Read the read-only October scoring database and its frozen PnP output."""
    document = json.loads(EVAL_POSES.read_text())
    frozen_views = {r["id"]:r for r in json.loads(VIEWS.read_text())}
    assert document["normalization"] == normalization
    assert document["training_map_unchanged"] and document["training_database_unchanged"]
    known = {r["image_id"]: r for r in images.values()}
    legacy = {}
    for row in document["records"]:
        side, number = row["frame_id"].split("_")
        number = int(number)
        if number not in expected or row["status"] != "LOCALIZED":
            continue
        key = side, number
        local_id = row["image_id"]
        assert local_id == db_ids[key]
        assert row["role"] == "evaluation" and row["source_rgb"]["sha256"] == index[key]["image_sha256"]
        count, cols, data = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (local_id,)).fetchone()
        xy = np.frombuffer(data, dtype="<f4").reshape(count,cols)[:,:2]
        feature_matches = defaultdict(set)
        for pair_id, rows, blob in db.execute(
            "SELECT pair_id,rows,data FROM two_view_geometries WHERE pair_id % ?=? AND rows>0",
            (COLMAP_PAIR_MAX, local_id),
        ):
            anchor = known.get(pair_id // COLMAP_PAIR_MAX)
            if anchor is None:
                continue
            track_matches = np.frombuffer(blob, dtype="<u4").reshape(rows,2)
            a, e = track_matches.T
            pids = anchor["all_obs"]["pid"]
            assert not len(a) or (a.max() < len(pids) and e.max() < len(xy))
            for ix, pid in zip(e, pids[a]):
                if pid >= 0:
                    feature_matches[ix].add(pid)
        point_to_features = defaultdict(list)
        for ix, hits in feature_matches.items():
            if len(hits) == 1:
                point_to_features[next(iter(hits))].append(ix)
        observations = np.array(
            [(xy[indices[0],0],xy[indices[0],1],pid)
             for pid,indices in sorted(point_to_features.items()) if len(indices) == 1], dtype=OBS)
        rotation = np.asarray(row["w2c_R"]).T
        pose = make_pose(rotation, np.asarray(row["camera_center"]))
        np.testing.assert_allclose(-rotation @ row["w2c_t"], pose[:3,3], atol=1e-8)
        legacy[key] = {"image_id": local_id, "pose": pose, "obs": observations,
                       "manifest_sha": row["source_rgb"]["sha256"], "virtual_K": images[side,941]["virtual_K"],
                       "provenance": "historic_evaluation_PnP_score_only"}
        if number in frozen_views and side == "left":
            np.testing.assert_allclose(pose, frozen_views[number]["c2w"], atol=1e-8)
    return legacy


def read_historical_points(images, evaluation_ids, normalization):
    want = set().union(*(set(images["left",i]["obs"]["pid"]) for i in evaluation_ids if ("left", i) in images))
    selected = {}
    with (SFM/"sparse/points3D.bin").open("rb") as stream:
        n, = struct.unpack("<Q", stream.read(8))
        for _ in range(n):
            pid, x, y, z, _r, _g, _b, _error, length = struct.unpack("<Q3d3BdQ", stream.read(51))
            if pid in want:
                selected[pid] = [x,y,z]
            stream.seek(length*8,1)
    if set(selected) != want:
        raise ValueError("at least one visual observation's point is absent from the COLMAP model")
    ids = np.array(sorted(selected))
    points = (np.array([selected[i] for i in ids]) - normalization["center"]) / normalization["radius"]
    return ids, points


def pair_stats(db, a, b, db_ids):
    key_a, key_b = db_ids.get(a), db_ids.get(b)
    if key_a is None or key_b is None or key_a == key_b:
        return None, None, None
    a, b = sorted((key_a, key_b))
    pair = a * COLMAP_PAIR_MAX + b
    tentative = db.execute("SELECT rows FROM matches WHERE pair_id=?", (pair,)).fetchone()
    verified = db.execute("SELECT rows,config FROM two_view_geometries WHERE pair_id=?", (pair,)).fetchone()
    return (tentative[0] if tentative else None, verified[0] if verified else None,
            verified[1] if verified else None)


def open_db(file=SFM / "database.db"):
    wal = file.with_suffix(".db-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"historical SQLite is not an immutable snapshot: {wal}")
    db = sqlite3.connect(f"file:{file}?mode=ro&immutable=1", uri=True)
    db_ids = {}
    for image_id, name in db.execute("SELECT image_id,name FROM images"):
        side, number = Path(name).stem.split("_")
        if 900 <= int(number) <= 1080:
            db_ids[side, int(number)] = image_id
    return db, db_ids
