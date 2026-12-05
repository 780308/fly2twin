"""Check whether recorded MCU, PPS and Livox metadata identify cam0 exposure."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

from audit_clock import CAPTURE, WINDOWS, checksum, json_save, read_csv, save_csv, stats


def ros_ns(time):
    return time.sec * 10**9 + time.nanosec


def mcu_ns(msg):
    # Verify against encoded sync_time and exact cam0 Header matches below.
    whole = datetime(msg.year, msg.month, msg.day, msg.hour, msg.minute, msg.second,
                     tzinfo=timezone.utc)
    return int(whole.timestamp()) * 10**9 + msg.microsecond * 1000


def run(root):
    source = CAPTURE / "metadata/info.bag"
    store = get_typestore(Stores.ROS1_NOETIC)
    messages = defaultdict(list)
    used_topics = ("/sharevins/shot", "/ssync/sync_time", "/livox/base_info", "/camera_agent/shot_trigger")
    with Reader(source) as reader:
        connections = [c for c in reader.connections if c.topic in used_topics]
        assert len(connections) == len(used_topics)
        for c in connections:
            store.register(get_types_from_msg(c.msgdef.data, c.msgtype))
        for c, t, raw in reader.messages(connections=connections):
            messages[c.topic].append((t, store.deserialize_ros1(raw, c.msgtype)))
        info = [{"topic": c.topic, "msgtype": c.msgtype, "count": c.msgcount, "md5": c.digest,
                 "definition": c.msgdef.data} for c in connections]
    shot = {mcu_ns(m): (b, m.id, m.photo_num) for b, m in messages["/sharevins/shot"]}
    assert len(shot) == len(messages["/sharevins/shot"])
    assert np.all(np.diff(np.array(list(shot), dtype="i8")) > 0)

    summary = {"source": str(source), "source_sha256": checksum(source), "metadata_topics": info, "windows": {}}
    for name in WINDOWS:
        path = root / name
        rgb = [r for r in read_csv(path / "rgb_timing.csv") if r["clock_policy"] == "header"]
        bag_range = [int(rgb[0]["bag_ns"]), int(rgb[-1]["bag_ns"])]
        rgb_ns = np.array([int(row["header_device_ns"]) for row in rgb])
        by_recording = {k: [(t, m) for t, m in v if bag_range[0] <= t <= bag_range[1]]
                        for k, v in messages.items() if k != "/sharevins/shot"}
        candidates = [t for t in shot if rgb_ns[0] <= t <= rgb_ns[-1]]
        used, missing, row_data = set(), [], []
        for row in rgb:
            rns, timestamp, seq = (int(row[s]) for s in ("bag_ns", "header_device_ns", "sequence"))
            if timestamp not in shot:
                missing.append(timestamp)
                row_data.append([row["raw_index"], seq, rns, timestamp, "unmatched", None, None, None, None, None])
                continue
            bns, event, photo = shot[timestamp]
            assert timestamp not in used
            used.add(timestamp)
            row_data.append([row["raw_index"], seq, rns, timestamp, "exact_unique_mcu_event",
                             timestamp, event, photo, bns, rns-bns])
        save_csv(path / "rgb_mcu_event_link.csv", [
            "raw_rgb_index", "cam0_ros_sequence", "cam0_bag_ns", "cam0_header_device_ns",
            "link_status", "mcu_datetime_ns", "mcu_id", "mcu_photo_num", "mcu_event_bag_ns",
            "cam0_bag_minus_mcu_event_bag_ns",
        ], row_data)
        save_csv(path / "mcu_unpaired_events.csv", ["mcu_datetime_ns", "mcu_event_bag_ns", "mcu_id", "mcu_photo_num"],
                 [[k, *shot[k]] for k in candidates if k not in used])
        sync_records = [[bag, ros_ns(v.header.stamp), v.header.seq, v.cmd, v.type, ros_ns(v.sync_time),
                         ros_ns(v.pps_time), ros_ns(v.rtk_time), ros_ns(v.pps_time)-ros_ns(v.sync_time)]
                        for bag, v in by_recording["/ssync/sync_time"]]
        save_csv(path / "metadata_pps.csv", [
            "bag_ns", "message_header_ns", "sequence", "cmd", "type", "mcu_sync_time_ns",
            "linux_pps_time_ns", "rtk_time_ns", "linux_pps_minus_mcu_sync_ns",
        ], sync_records)
        lidar_records = [[bag, ros_ns(v.header.stamp), v.header.seq, v.cur_work_state, v.last_sync_time,
                          v.local_time_now, v.time_offset, v.time_sync_type, v.lidar_diag_status]
                         for bag, v in by_recording["/livox/base_info"]]
        save_csv(path / "metadata_livox_clock.csv", [
            "bag_ns", "message_header_ns", "sequence", "work_state", "last_sync_time_raw",
            "local_time_now_raw", "time_offset_raw_unit_undocumented", "time_sync_type", "lidar_diagnostic_status",
        ], lidar_records)
        triggers = [[bag, ros_ns(v.header.stamp), v.header.seq, v.img_view, v.shutter_mode, v.interval_set]
                    for bag, v in by_recording["/camera_agent/shot_trigger"]]
        save_csv(path / "metadata_camera_trigger.csv", [
            "bag_ns", "message_header_ns", "sequence", "img_view", "shutter_mode", "interval_set",
        ], triggers)
        exact = [r for r in row_data if r[4] == "exact_unique_mcu_event"]
        intervals = np.diff([r[7] for r in exact])
        summary["windows"][name] = {
            "cam0_frames": len(rgb), "exact_unique_mcu_event_matches": len(exact), "cam0_unmatched_ns": missing,
            "mcu_events_in_first_to_last_cam0_device_time": len(candidates),
            "mcu_events_in_cam0_span_without_frame": len(set(candidates)-used),
            "mcu_event_ids_at_rgb_gaps": [[a[6], b[6]] for a, b in zip(exact, exact[1:]) if b[6]-a[6] > 1],
            "cam0_ros_sequence_minus_mcu_id": dict(Counter(r[1] - r[6] for r in exact)),
            "cam0_bag_minus_mcu_event_bag_ms": stats([r[-1] for r in exact], 1e6),
            "cam0_header_minus_mcu_event_ns": stats([r[3] - r[5] for r in exact]),
            "mcu_ids_step": dict(Counter(int(v) for v in np.diff([r[6] for r in exact]))),
            "mcu_photo_num_step": dict(Counter(int(v) for v in intervals)),
            "pps_messages": len(sync_records),
            "pps_mcu_delta_1000_ms_steps": int(np.sum(np.diff(np.array(sync_records)[:, 5]) == 10**9)),
            "pps_rtk_zero_count": int(np.sum(np.array(sync_records)[:, 7] == 0)),
            "pps_linux_minus_mcu_median_integer_ns": int(np.sort(np.array(sync_records)[:, -1])[len(sync_records)//2]),
            "pps_linux_minus_mcu_spread_ms": float(np.ptp(np.array(sync_records)[:, -1]) / 1e6),
            "livox_sync_codes": dict(Counter(r[-2] for r in lidar_records)),
            "livox_offset_raw_min_p50_p90_p95_max": stats([r[-3] for r in lidar_records]),
            "camera_agent_trigger_messages": len(triggers),
            "camera_agent_trigger_view_codes": dict(Counter(r[3] for r in triggers)),
            "camera_agent_trigger_shutter_codes": dict(Counter(r[4] for r in triggers)),
            "camera_agent_trigger_interval_set_values": sorted({r[5] for r in triggers}),
            "camera_agent_trigger_header_inside_cam0_device_ns_count": int(sum(rgb_ns[0] <= r[1] <= rgb_ns[-1] for r in triggers)),
            "camera_optical_exposure_start_mid_end_or_trigger_to_exposure_verified": False,
        }
    assert all(v["exact_unique_mcu_event_matches"] == v["cam0_frames"] for v in summary["windows"].values())
    summary["mcu_event_control_offset_s"] = 0
    summary["interpretation"] = (
        "The exact unique MCU timestamp label is independently present in device metadata. "
        "Firmware/driver linkage to physical trigger edge and camera exposure integration interval are unavailable. "
        "PPS and bag time do not replace the timestamp on the RGB measurement."
    )
    json_save(root / "capture_metadata.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("all", choices=["all"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.out)
