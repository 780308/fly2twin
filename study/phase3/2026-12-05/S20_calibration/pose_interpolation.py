"""Sample one fixed FAST-LIO trajectory under three interpolation models."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

from audit_clock import brackets, stats


METHODS = ("linear_slerp", "imu_anchored", "lio_spline")
GRAVITY_M_S2 = 9.809
MAX_IMU_GAP_S = .015


def interpolate_columns(t, knots, values):
    return np.column_stack([np.interp(t, knots, axis) for axis in values.T])


def anchored_imu(t, attitudes, pos, imu_t, readings, gyro_bias, accel_bias, gravity, velocity):
    # These raw MID-360 records have accelerometer norm ~1 g. Use nominal g;
    # the proprietary packet scale and FAST-LIO's estimated startup norm differ.
    if imu_t[0] > t[0] or imu_t[-1] < t[-1]:
        raise ValueError("raw IMU does not enclose all FAST-LIO anchors")
    merged = np.unique(np.concatenate([t, imu_t[(imu_t > t[0]) & (imu_t < t[-1])]]))
    sample = interpolate_columns(merged, imu_t, readings)
    cuts = np.searchsorted(merged, t)
    all_rot, all_pos, all_vel = [], [], []
    raw_rot_error, raw_end_error, raw_vel_error = [], [], []
    unsupported = []
    for index, (i, j) in enumerate(zip(cuts, cuts[1:])):
        timeline = merged[i:j+1]
        dt = np.diff(timeline)
        imu_overlap = imu_t[np.searchsorted(imu_t, t[index], side="right")-1:
                            np.searchsorted(imu_t, t[index+1], side="left")+1]
        if np.max(np.diff(imu_overlap)) > MAX_IMU_GAP_S:
            unsupported.append(index)
        gyro = sample[i:j+1, :3] - gyro_bias[index]
        acceleration = sample[i:j+1, 3:] * GRAVITY_M_S2 - accel_bias[index]
        propagated = [attitudes[index]]
        for duration, midpoint_gyro in zip(dt, (gyro[1:] + gyro[:-1]) / 2):
            propagated.append(propagated[-1] * Rotation.from_rotvec(midpoint_gyro * duration))
        raw_attitudes = Rotation.concatenate(propagated)
        local_t = timeline - timeline[0]
        interval = local_t[-1]
        fraction = local_t / interval
        adjustment = (raw_attitudes[-1].inv() * attitudes[index+1]).as_rotvec()
        attitude = raw_attitudes * Rotation.from_rotvec(fraction[:, None] * adjustment)
        world_acc = attitude.apply(acceleration) + gravity[index]
        speed = velocity[index] + cumulative_trapezoid(world_acc, local_t, initial=0, axis=0)
        location = pos[index] + cumulative_trapezoid(speed, local_t, initial=0, axis=0)
        ep = pos[index+1] - location[-1]
        ev = velocity[index+1] - speed[-1]
        # Correction has zero value and derivative at the left anchor, and the
        # measured position/velocity discrepancies at the right anchor.
        u = fraction[:, None]
        correction = (3*u**2 - 2*u**3) * ep + interval * (u**3 - u**2) * ev
        derivative = (6*u - 6*u**2) * ep / interval + (3*u**2 - 2*u) * ev
        raw_rot_error.append(np.degrees(np.linalg.norm(adjustment)))
        raw_end_error.append(np.linalg.norm(ep))
        raw_vel_error.append(np.linalg.norm(ev))
        all_rot.append(attitude.as_quat()[:-1])
        all_pos.append((location + correction)[:-1])
        all_vel.append((speed + derivative)[:-1])
    all_rot.append(attitudes[-1:].as_quat())
    all_pos.append(pos[-1:])
    all_vel.append(velocity[-1:])
    rotations = Slerp(merged, Rotation.from_quat(np.concatenate(all_rot)))
    positions = CubicHermiteSpline(merged, np.concatenate(all_pos), np.concatenate(all_vel), extrapolate=False)
    return rotations, positions, unsupported, {
        "imu_knot_count": len(merged),
        "unsupported_lio_interval_count": len(unsupported),
        "raw_imu_gap_ms_min_p50_p90_p95_max": stats(np.diff(imu_t) * 1000),
        "unclosed_imu_endpoint_rotation_deg_min_p50_p90_p95_max": stats(raw_rot_error),
        "unclosed_imu_endpoint_position_m_min_p50_p90_p95_max": stats(raw_end_error),
        "unclosed_imu_endpoint_speed_m_s_min_p50_p90_p95_max": stats(raw_vel_error),
    }


class Trajectories:
    def __init__(self, measurements):
        self.pose_ns = measurements["pose_ns"]
        self.epoch = self.pose_ns[0]
        t = self.seconds(self.pose_ns)
        self.t = t
        attitudes = Rotation.from_quat(measurements["quat"])
        pos = measurements["pos"]
        self.models = {"linear_slerp": (Slerp(t, attitudes), lambda q: interpolate_columns(q, t, pos)),
                       "lio_spline": (RotationSpline(t, attitudes), CubicSpline(t, pos, extrapolate=False))}
        imu_r, imu_p, unsupported, self.imu_diagnostics = anchored_imu(
            t, attitudes, pos, self.seconds(measurements["imu_ns"]), measurements["imu"],
            measurements["gyro_bias"], measurements["accel_bias"], measurements["gravity"], measurements["vel"])
        self.models["imu_anchored"] = (imu_r, imu_p)
        self.imu_invalid = np.asarray(unsupported, dtype=int)
        self.anchor_error = {}
        for method in METHODS:
            r, p = self.eval(method, t)
            self.anchor_error[method] = {
                "max_m": float(np.max(np.linalg.norm(p - pos, axis=1))),
                "max_deg": float(np.max(np.degrees((Rotation.from_matrix(r).inv() * attitudes).magnitude()))),
            }
            assert self.anchor_error[method]["max_m"] < 1e-8 and self.anchor_error[method]["max_deg"] < 1e-5

    def seconds(self, query_ns):
        return (query_ns - self.epoch) / 1e9

    def supported(self, method, query_ns):
        left, _, _, valid = brackets(query_ns, self.pose_ns)
        if method == "imu_anchored" and len(self.imu_invalid):
            valid &= ~np.isin(left, self.imu_invalid)
        return valid

    def eval(self, method, t):
        rot, pos = self.models[method]
        return rot(t).as_matrix(), pos(t)


def relative_body(trajectory, method, times, offset_s):
    a, b = times.T + offset_s
    R_a, p_a = trajectory.eval(method, a)
    R_b, p_b = trajectory.eval(method, b)
    b_inv = R_b.transpose(0, 2, 1)
    return b_inv @ R_a, (b_inv @ (p_a - p_b)[..., None])[..., 0]


def angular_error(r_body, r_bc, measured):
    estimate = r_bc.T @ r_body @ r_bc
    return np.degrees((measured.inv() * Rotation.from_matrix(estimate)).magnitude())


def transfer_error(r_body, u_body, R, trans, dir_camera):
    candidate = (r_body - np.eye(3)) @ trans + u_body
    local = candidate @ R
    scale = np.linalg.norm(local, axis=1)
    dot = np.sum(local * dir_camera, axis=1)
    return np.degrees(np.arccos(np.clip(dot / np.maximum(scale, 1e-12), -1, 1)))
