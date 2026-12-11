"""Fit temporally disjoint cam0 silhouettes to motion compensated MID-360 depth jumps."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from audit_clock import WINDOWS, checksum, json_save, paths, read_csv, save_csv
from evaluate_binding import transform_returns
from pose_interpolation import Trajectories

METHOD = "imu_anchored"
TRAIN = {"early": (8, 198), "late": (215, 397)}
TEMPORAL = (420, 600)
# Parameters are in physically scaled coordinates for the optimizer.
UNITS = np.array([np.pi/180]*3 + [.035]*3 + [.010])
LIMIT = np.array([6]*3 + [5]*3 + [4])
STARTS = [(0,0,0,0,0,0,0), (3,-2,1,2,-1,1,2), (-3,2,-1,-2,1,-1,-2),
          (1,3,-2,-1,2,-2,1), (-1,-3,2,1,-2,2,-1)]
GAP_NS = 520_000_000


def state(vendor, x):
    r = vendor[:3, :3] @ Rotation.from_rotvec(UNITS[:3]*x[:3]).as_matrix()
    t = vendor[:3, 3] + vendor[:3, :3] @ (UNITS[3:6]*x[3:6])
    return r, t, UNITS[6]*x[6]


def poses(trajectory, times, vendor, x):
    r_bc, t_bc, dt = state(vendor, x)
    r, t = trajectory.eval(METHOD, trajectory.seconds(times) + dt)
    return r @ r_bc, t + r @ t_bc


def project(camera_xyz, K):
    return (camera_xyz @ K.T)[..., :2] / np.maximum(camera_xyz[..., 2:3], .01)


def distance_image(gray):
    edge = cv2.Canny(cv2.GaussianBlur(gray, (3,3), .7), 45, 100)
    return cv2.distanceTransform(255-edge, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def front_hits(xyz, K, shape):
    pixels = np.rint(project(xyz, K)).astype(int)
    x, y = pixels.T
    h, w = shape
    valid = (xyz[:, 2] > .5) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ids = np.flatnonzero(valid)
    flat = y[valid]*w + x[valid]
    order = np.lexsort((xyz[ids, 2], flat))
    _, first = np.unique(flat[order], return_index=True)
    chosen = ids[order[first]]
    return chosen, pixels[chosen]


def jump_points(world, K, shape, attitude, center):
    """Fix candidate return IDs at vendor projection, using near and far support."""
    xyz = (world-center) @ attitude
    ids, pixels = front_hits(xyz, K, shape)
    x, y = pixels.T
    d = np.full(shape, np.inf, np.float32)
    d[y, x] = xyz[ids, 2]
    near = minimum_filter(d, size=9)
    far = maximum_filter(np.where(np.isfinite(d), d, -np.inf), size=9)
    own = d[y, x]
    ok = ((own - near[y, x] < .09) & (far[y, x] - own > np.maximum(.30, .08*own))
          & (x > 42) & (x < shape[1]-43) & (y > 42) & (y < shape[0]-43))
    ids, pixels = ids[ok], pixels[ok]
    points = []
    # Limit repeated samples along a dominant contour and preserve distance bands.
    for lo, hi in ((.5,2), (2,4), (4,12)):
        band = (xyz[ids, 2] >= lo) & (xyz[ids, 2] < hi)
        cell = pixels[band]//13
        _, first = np.unique(cell, axis=0, return_index=True)
        take = ids[band][first]
        if len(take) > 120:
            take = take[np.linspace(0, len(take)-1, 120, dtype=int)]
        points.extend(take.tolist())
    return world[points], len(ids)


@dataclass
class Sample:
    index: int
    ns: int
    points: np.ndarray
    distance: np.ndarray
    gray: np.ndarray


class Window:
    def __init__(self, replay, name):
        _, _, self.reference = paths(name)
        self.rows = read_csv(self.reference / "visual/frames.csv")
        self.replay = replay/name
        import json
        transform = json.loads((self.replay/"transforms.json").read_text())
        self.K = np.array(transform["K_undistorted"])
        self.vendor = np.array(transform["T_imu_from_camera_phaseII"])
        with np.load(self.replay/"measurements.npz") as raw:
            self.tr = Trajectories(raw)
            xyz, valid = transform_returns(raw, self.tr, METHOD, np.array(transform["T_imu_from_lidar"]))
            self.world = xyz[valid]
            self.point_ns = raw["lidar_ns"][valid]
        order = np.argsort(self.point_ns, kind="stable")
        self.world, self.point_ns = self.world[order], self.point_ns[order]

    def cloud(self, ns, half=GAP_NS):
        lo, hi = np.searchsorted(self.point_ns, (ns-half, ns+half))
        return self.world[lo:hi]

    def sample(self, i):
        row = self.rows[i]
        ns = int(row["header_ns"])
        if not self.tr.supported(METHOD, ns+np.arange(-40, 41)*1_000_000).all():
            return None, "no_common_pose_bracket", 0, 0
        gray = cv2.imread(str(self.reference/"visual/images"/row["image"]), cv2.IMREAD_GRAYSCALE)
        r, t = poses(self.tr, np.array([ns]), self.vendor, np.zeros(7))
        cloud = self.cloud(ns)
        points, near_ids = jump_points(cloud, self.K, gray.shape, r[0], t[0])
        if len(points) < 20:
            return None, "fewer_than_20_candidates", near_ids, len(points)
        return Sample(i, ns, points, distance_image(gray), gray), "ok", near_ids, len(points)


class Residual:
    def __init__(self, window, samples):
        self.window = window
        self.samples = samples
        self.times = np.array([s.ns for s in samples])
        self.blocks = np.repeat(np.arange(len(samples)), [len(s.points) for s in samples])
        self.points = np.concatenate([s.points for s in samples])
        self.lengths = np.array([len(s.points) for s in samples])
        self.frame_start = np.r_[0, np.cumsum(self.lengths)]
        self.weights = np.repeat(np.sqrt(np.median(self.lengths)/self.lengths), self.lengths)

    def pixels(self, x):
        r, t = poses(self.window.tr, self.times, self.window.vendor, x)
        xyz = (self.points-t[self.blocks])[:, None, :] @ r[self.blocks]
        xyz = xyz[:, 0, :]
        return project(xyz, self.window.K), xyz[:, 2]

    def __call__(self, x, weight=True):
        uv, z = self.pixels(x)
        errors = []
        for i, s in enumerate(self.samples):
            sl = slice(*self.frame_start[i:i+2])
            pix = uv[sl]
            # Out of view stays in the denominator at the image diagonal.
            err = map_coordinates(s.distance, pix.T[::-1], order=1, mode="constant", cval=800.)
            err[z[sl] <= .5] = 800.
            errors.extend(err)
        return np.array(errors)*self.weights if weight else np.array(errors)


def pct(x):
    return np.percentile(x, [50,90]).tolist() if len(x) else None


def fit(res):
    arms = []
    for dt_free in (False, True):
        n = 7 if dt_free else 6
        for seed, start in enumerate(STARTS):
            def residual(x):
                return res(np.pad(x, (0,7-n)))
            # Explicit central differences in physical units avoid optimizer's tiny step
            # disappearing in the floating-point distance transform.
            def jac(x):
                delta = np.eye(n)*.015
                return np.column_stack([(residual(x+d)-residual(x-d))/.03 for d in delta])
            f = least_squares(residual, np.array(start[:n], dtype=float), jac=jac, loss="soft_l1",
                              f_scale=3., bounds=(-LIMIT[:n], LIMIT[:n]), max_nfev=70)
            x = np.pad(f.x, (0,7-n))
            j = jac(f.x)
            r, t, dt = state(res.window.vendor, x)
            # Frame-cluster sandwich with linearization at the fitted local minimum.
            raw_e = residual(f.x)
            w = (1 + (raw_e/3.)**2)**(-.5)
            bread = np.linalg.pinv(j.T @ (w[:, None]**3 * j))
            scores = np.add.reduceat(j * (w*raw_e)[:, None], res.frame_start[:-1], axis=0)
            cov = bread @ (scores.T @ scores) @ bread
            arms.append(dict(free_dt=dt_free, seed=seed, start=list(start),
                             x=x.tolist(), cost=float(f.cost), optimized=bool(f.success),
                             exit=int(f.status), message=f.message, nfev=f.nfev,
                             at_bound=np.flatnonzero(abs(f.x) > LIMIT[:n]-.03).tolist(),
                             px_p50_p90=pct(res(x, weight=False)), rt_delta_rotvec_deg=x[:3].tolist(),
                             rt_delta_cam_translation_m=(x[3:6]*UNITS[3:6]).tolist(), dt_s=float(dt),
                             translation_imu_m=t.tolist(), R_imu_from_cam=r.tolist(),
                             jac_singular_values=np.linalg.svd(j, compute_uv=False).tolist(),
                             local_cluster_se_deg_m_s=(np.sqrt(np.maximum(np.diag(cov),0))*
                                                       np.r_[np.ones(3),UNITS[3:]][:n]).tolist()))
    return arms


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    receipts = []
    fitted = {}
    for name in WINDOWS:
        window = Window(args.replay, name)
        fitted[name] = {}
        for block, (lo,hi) in TRAIN.items():
            pool = [i for i in range(lo,hi) if window.rows[i]["spatial_fit"]=="True"]
            selected = np.array(pool)[np.linspace(0,len(pool)-1,32,dtype=int)]
            samples = []
            for i in selected:
                s, why, near_ids, points = window.sample(i)
                receipts.append([name,block,i,window.rows[i]["header_ns"],why,near_ids,points])
                if s is not None:
                    samples.append(s)
            res = Residual(window,samples)
            arms = fit(res)
            baseline = pct(res(np.zeros(7),weight=False))
            best = {str(dt): min((a for a in arms if a["free_dt"]==dt), key=lambda a:a["cost"])
                    for dt in (False,True)}
            fitted[name][block] = {"block_start_stop": [lo,hi], "selected": selected.tolist(),
                                   "usable": [int(s.index) for s in samples], "vendor_baseline_px":baseline,
                                   "best":best, "all_starts":arms}
            print(name, block, len(samples), baseline,
                  [(k,v["px_p50_p90"],v["dt_s"]) for k,v in best.items()], flush=True)
    save_csv(args.out/"train_manifest.csv", ["window","block","sample","header_ns","status",
                                            "raw_jump_ids","thinned_jump_points"], receipts)
    json_save(args.out/"fit.json", fitted)
    json_save(args.out/"fit_identity.json", {"input_replay": str(args.replay.resolve()),
             "source_sha256":checksum(Path(__file__)), "train_blocks":TRAIN, "starts":STARTS,
             "python":__import__("sys").version,"opencv":cv2.__version__,"numpy":np.__version__,
             "scipy":__import__("scipy").__version__,"local_cloud_half_width_ns": GAP_NS,
             "input_manifest": {n: {str(p):checksum(p) for p in
               [args.replay/n/"measurements.npz",args.replay/n/"transforms.json",
                paths(n)[2]/"visual/frames.csv",*(paths(n)[2]/"visual/images"/f"{i:06d}.jpg"
                      for b in fitted[n].values() for i in b["selected"])]} for n in WINDOWS}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
