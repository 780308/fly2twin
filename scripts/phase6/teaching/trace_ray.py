"""Read a historical floor9 ray through the Phase II mapper and its raw ROS source."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

M6 = Path(__file__).resolve().parents[3] / "study/phase2/2026-12-01/M6_navigation"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def select_ray(run, output):
    sys.path.insert(0, str(M6))
    from build_occupancy import ray_evidence

    ray_file = run / "recording/rays.npz"
    grid_file = run / "occupancy_retry/occupancy.npz"
    with np.load(ray_file) as rays:
        endpoints = rays["endpoints"]
        origins = rays["origins"]
        packet = rays["packet_index"]
    with np.load(grid_file) as grid:
        shift = grid["T_world_from_level"][:3, 3]
        endpoints += shift
        origins += shift
        hit, free, state = [grid[key] for key in ("hit_frames", "free_frames", "state")]
        origin = grid["grid_origin_m"]
        resolution = float(grid["resolution_m"])
        plane = grid["floor_plane"]
        historical_nav = grid["state_2d"]
        historical_pass = grid["footprint_pass"]
        floor = grid["floor_evidence_frames"]
    # A corridor traversed by the Phase V loop, provisionally shared with Phase VI.
    low, high, aisle_y = 87, 126, 53
    border = origin[1] + (aisle_y + 0.5) * resolution
    direction = endpoints - origins
    crosses = (np.signbit(origins[:, 1] - border) != np.signbit(endpoints[:, 1] - border))
    rows = np.flatnonzero(crosses)
    fraction = (border - origins[rows, 1]) / direction[rows, 1]
    crossing = origins[rows] + direction[rows] * fraction[:, None]
    corridor_x = (crossing[:, 0] - origin[0]) / resolution
    floor_at_crossing = crossing[:, :2] @ plane[:2] + plane[2]
    height = crossing[:, 2] - floor_at_crossing
    rows = rows[(corridor_x >= low) & (corridor_x <= high + 1) & (height > .12) & (height < .30)]
    end_cell = np.floor((endpoints[rows] - origin) / resolution).astype(int)
    inside = ((end_cell >= 0) & (end_cell < state.shape)).all(1)
    rows, end_cell = rows[inside], end_cell[inside]
    rows = rows[state[tuple(end_cell.T)] == 1]
    measured = hit >= 2
    # Keep the first raw row with both a confirmed obstacle endpoint and a
    # positive free vote on a usable corridor cell.
    for row in rows:
        votes, stopped = ray_evidence(origins[row:row + 1], endpoints[row:row + 1], packet[row:row + 1],
                                      hit, measured, origin, resolution)
        cells = np.argwhere(votes)
        x, y = cells[:, :2].T
        overlap = ((x >= low) & (x <= high) & (y == aisle_y) &
                   historical_pass[x, y] & (state[tuple(cells.T)] == 0))
        if overlap.any():
            selected = cells[overlap][0]
            break
    else:
        raise ValueError("No observed corridor ray found")
    last = np.floor((endpoints[row] - origin) / resolution).astype(int)
    probes = (selected, last, [selected[0], selected[1], state.shape[-1] - 1])
    statistics = []
    for cell in probes:
        i, j, k = map(int, cell)
        statistics.append(dict(ijk=[i, j, k], center_xyz_m=(origin + (np.array(cell) + .5) * resolution).tolist(),
                               voxel_state=int(state[i, j, k]), endpoint_packets=int(hit[i, j, k]),
                               ray_free_packets=int(free[i, j, k]), exact_single_ray_vote=int(votes[i, j, k]),
                               floor_packets=int(floor[i, j]), phase2_nav=int(historical_nav[i, j]),
                               phase2_footprint_pass=bool(historical_pass[i, j])))
    packet_rows = np.flatnonzero(packet == packet[row])
    save(output, dict(ray_file=str(ray_file), grid_file=str(grid_file), ray_row=int(row),
                      packet_index=int(packet[row]), row_in_packet=int(row - packet_rows[0]),
                      packet_used_rows=len(packet_rows), origin_world_m=origins[row].tolist(),
                      endpoint_world_m=endpoints[row].tolist(), grid_origin_m=origin.tolist(),
                      resolution_m=resolution, grid_shape=list(state.shape),
                      first_occupied_stops=int(stopped), single_ray_free_cell_count=len(cells),
                      single_ray_free_cells_ijk=cells.tolist(), probes=statistics))


def verify_raw(map_receipt, output):
    from rosbags.rosbag1 import Reader
    from scipy.spatial.transform import Rotation, Slerp
    import yaml

    sys.path.insert(0, str(M6))
    from read_recording import LIDAR, point_poses, read_odometry, read_packet, valid_returns

    map_result = json.loads(map_receipt.read_text())
    ray_file = Path(map_result["ray_file"])
    metadata = json.loads(ray_file.with_name("recording.json").read_text())
    bag = Path(metadata["raw_bag"])
    lio = Path(metadata["lio_run"]) / "records"
    consumer = lio / "consumer_topics.bag"
    source_packet_index = map_result["packet_index"]
    with ray_file.with_name("packets.csv").open() as stream:
        packet_row = list(csv.DictReader(stream))[source_packet_index]
    record_ns = int(packet_row["record_ns"])
    with Reader(bag) as reader:
        connections = [c for c in reader.connections if c.topic == LIDAR]
        [(_, recorded, payload)] = reader.messages(connections=connections, start=record_ns, stop=record_ns + 1)
    seq, header, timebase, points = read_packet(payload)
    assert (seq, recorded, header, timebase) == tuple(int(packet_row[key]) for key in
                                                      ("sequence", "record_ns", "header_ns", "timebase_ns"))
    pose_ns, positions, quaternions = read_odometry(consumer)
    accepted, _ = valid_returns(points)
    stride = metadata["stride"]
    sampled = accepted[source_packet_index % stride::stride]
    point_ns = timebase + points["offset"][sampled].astype("i8")
    r = np.searchsorted(pose_ns, point_ns, side="right").clip(max=len(pose_ns) - 1)
    l = (np.searchsorted(pose_ns, point_ns, side="right") - 1).clip(min=0)
    keep = ((pose_ns[l] <= point_ns) & (point_ns <= pose_ns[r]) & (pose_ns[r] - pose_ns[l] <= 120_000_000))
    assert keep.sum() == map_result["packet_used_rows"]
    row = map_result["row_in_packet"]
    idx = int(sampled[keep][row])
    ns = int(point_ns[keep][row])
    left, right = int(l[keep][row]), int(r[keep][row])
    relative_pose = (pose_ns - pose_ns[0]) / 1e9
    slerp = Slerp(relative_pose, Rotation.from_quat(quaternions))
    pose, imu_pos = point_poses([(ns - int(pose_ns[0])) / 1e9], relative_pose, positions, slerp)
    params = yaml.safe_load((lio / "resolved_params.yaml").read_text())
    rot = Rotation.from_matrix(np.asarray(params["mapping"]["extrinsic_R"]).reshape(3, 3))
    trans = np.asarray(params["mapping"]["extrinsic_T"])
    xyz = points["xyz"][idx]
    point_imu = rot.apply(xyz) + trans
    point_lio = pose.apply(point_imu)[0] + imu_pos[0]
    origin_lio = pose.apply(trans)[0] + imu_pos[0]
    level = Rotation.from_matrix(metadata["camera_init_to_level_rotation"])
    with np.load(map_result["grid_file"]) as grid:
        shift = grid["T_world_from_level"][:3, 3]
    packed = level.apply([origin_lio, point_lio]).astype("f4")
    packed += shift
    np.testing.assert_allclose(packed, [map_result["origin_world_m"], map_result["endpoint_world_m"]],
                               rtol=0, atol=5e-7)
    save(output, dict(map_result, raw_bag=str(bag), consumer_bag=str(consumer),
                      source_packet=packet_row, raw_point_index=idx, raw_xyz_m=xyz.tolist(),
                      range_m=float(np.linalg.norm(xyz)), reflectivity=int(points["reflectivity"][idx]),
                      tag=int(points["tag"][idx]), line=int(points["line"][idx]),
                      point_offset_ns=int(points["offset"][idx]), point_ns=ns,
                      pose_brackets=dict(row=[left, right], pose_ns=pose_ns[[left, right]].tolist(),
                                         xyz_m=positions[[left, right]].tolist(),
                                         xyzw=quaternions[[left, right]].tolist()),
                      interpolation_weight=(ns - int(pose_ns[left])) / int(pose_ns[right] - pose_ns[left]),
                      interpolated_imu_xyz_m=imu_pos[0].tolist(), interpolated_imu_xyzw=pose.as_quat()[0].tolist(),
                      T_imu_from_lidar=metadata["T_imu_from_lidar"], point_in_imu_m=point_imu.tolist(),
                      origin_lio_m=origin_lio.tolist(), endpoint_lio_m=point_lio.tolist(),
                      R_level_from_lio=metadata["camera_init_to_level_rotation"], shift_world_m=shift.tolist(),
                      origin_level_m=level.apply(origin_lio).tolist(), endpoint_level_m=level.apply(point_lio).tolist(),
                      reconstructed_world_f32_m=packed.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("map", "raw"):
        op = sub.add_parser(command)
        op.add_argument("source", type=Path)
        op.add_argument("output", type=Path)
    args = parser.parse_args()
    (select_ray if args.command == "map" else verify_raw)(args.source, args.output)


if __name__ == "__main__":
    main()
