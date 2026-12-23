"""Associate public sequences and freeze disjoint build, development and confirmation groups."""
from pathlib import Path
import csv
from collections import Counter

from scripts.phase12.runtime import sha

TABLES = {"fr3": ("rgb.txt", "depth.txt", "groundtruth.txt", "accelerometer.txt"),
          "icl": ("associations.txt", "livingRoom0.gt.freiburg", "livingRoom0n.gt.sim")}
K_DEFAULT = {"fr3": (535.4, 539.2, 320.1, 247.6), "icl": (481.2, 480., 319.5, 239.5)}
WINDOWS = (("dev", .25, .35), ("confirm", .85, .95))
GUARD_S = .5
MAX_DT, MAX_GAP = .02, .04


def lines(path):
    return [s.split() for s in path.read_text().splitlines() if s.strip() and not s.lstrip().startswith("#")]


def indices(scene, raw):
    if scene == "fr3":
        return {s: [(float(x[0]), x[1]) for x in lines(raw/f"{s}.txt")] for s in ("rgb", "depth")}
    pairs = lines(raw/"associations.txt")
    return {s: [(int(x[i])/30, x[i+1]) for x in pairs] for s, i in (("rgb",2), ("depth",0))}


def inventory(scene, raw):
    result = {}
    for name in TABLES[scene]:
        if not (raw/name).resolve(strict=True).is_relative_to(raw):
            raise ValueError("Index leaves input root")
        result[name] = sha(raw/name)
    for modality, stream in indices(scene, raw).items():
        previous = float("-inf")
        for timestamp, name in stream:
            p = Path(name)
            if (p.parts != (modality, p.name) or name in result or p.suffix != ".png"
                    or not (raw/p).resolve(strict=True).is_relative_to(raw) or timestamp <= previous):
                raise ValueError(f"Invalid {modality} record: {name}")
            result[name] = sha(raw/p)
            previous = timestamp
    return result


def split_pair(a, b, first, last):
    lower, upper = sorted((a,b))
    for role, begin, end in WINDOWS:
        t0, t1 = first + begin*(last-first), first + end*(last-first)
        if t0 <= lower and upper < t1:
            return role
        if upper >= t0-GUARD_S and lower < t1+GUARD_S:
            return "buffer"
    return "build"


def evenly(values, count):
    import numpy as np
    return np.array(values, dtype=int)[np.rint(np.linspace(0,len(values)-1,min(len(values),count))).astype(int)]


def fr3_poses(raw, streams):
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    mocap = np.loadtxt(raw/"groundtruth.txt")
    times = mocap[:,0]
    if (not np.isfinite(mocap).all() or np.any(np.diff(times) <= 0)
            or not np.allclose(np.linalg.norm(mocap[:,4:],axis=1),1.,atol=1e-3)):
        raise ValueError("Non-monotonic or invalid motion capture")
    delta = times-times[0]
    rotate = Slerp(delta, Rotation.from_quat(mocap[:,4:]))
    rgb, depth = streams["rgb"], streams["depth"]
    ds = np.array([t for t,_ in depth])
    possible = []
    for i, (t,_) in enumerate(rgb):
        for j in range(np.searchsorted(ds,t-MAX_DT), np.searchsorted(ds,t+MAX_DT,side="right")):
            possible.append((abs(t-ds[j]),i,j))
    used_rgb, used_z, pairs = set(), set(), []
    for err,i,j in sorted(possible):
        if i in used_rgb or j in used_z:
            continue
        used_rgb.add(i)
        used_z.add(j)
        pairs.append((i,j))
    pairs = sorted(pairs)
    clock = np.array([[rgb[i][0],depth[j][0]] for i,j in pairs])
    right = np.clip(np.searchsorted(times,clock),1,len(times)-1)
    gap = (times[right]-times[right-1]).max(axis=1)
    keep = ((clock >= times[0]) & (clock <= times[-1])).all(axis=1) & (gap <= MAX_GAP)
    actual = [(i,j,float(g)) for (i,j),g,k in zip(pairs,gap,keep) if k]

    def poses(t):
        a = np.tile(np.eye(4),(len(t),1,1))
        a[:,:3,:3] = rotate(t-times[0]).as_matrix()
        a[:,:3,3] = np.column_stack([np.interp(t,times,v) for v in mocap[:,1:4].T])
        return a
    report = dict(association="one-to-one increasing absolute RGB-depth skew, <=20ms; SLERP xyzw",
                  unpaired_rgb=len(rgb)-len(pairs), unpaired_depth=len(depth)-len(pairs),
                  no_valid_pose=int((~keep).sum()), pose_gap_limit_s=MAX_GAP,
                  axes="TUM mocap, positive Z up", distortion="rectified by publisher", units="metres")
    return actual, poses(clock[keep,0]), poses(clock[keep,1]), np.eye(4), report


def icl_poses(raw, streams):
    import numpy as np
    from scipy.spatial.transform import Rotation
    rel = np.loadtxt(raw/"livingRoom0.gt.freiburg")
    glob = np.loadtxt(raw/"livingRoom0n.gt.sim").reshape(-1,3,4)
    if rel.shape != (len(glob),8) or not np.array_equal(rel[:,0],np.arange(1,len(rel)+1)):
        raise ValueError("Unexpected ICL pose numbering")
    # The TUM relative-pose file still describes the POV camera basis.
    base = glob[0,:,:3].T
    delta_t = (glob[:,:,3]-glob[0,:,3]) @ base.T
    delta_R = base @ glob[:,:,:3]
    et = float(abs(delta_t-(rel[:,1:4]-rel[0,1:4])).max())
    er = float(abs(delta_R-Rotation.from_quat(rel[:,4:]).as_matrix()).max())
    if max(et,er) > 3e-5:
        raise ValueError(f"Published trajectories disagree: {et}, {er}")
    # S: world x,z,y. F: re-express POV's negative fy as a positive-fy optical camera.
    S = np.eye(4)[[0,2,1,3]]
    F = np.diag([1.,-1.,1.])
    poses = np.tile(np.eye(4),(len(glob),1,1))
    poses[:,:3,:3] = Rotation.from_matrix(S[:3,:3] @ glob[:,:,:3] @ F).as_matrix()
    poses[:,:3,3] = glob[:,:,3] @ S[:3,:3].T
    pairs = []
    for i in range(1,len(glob)+1):
        for modality in ("rgb","depth"):
            if streams[modality][i] != (i/30,f"{modality}/{i}.png"):
                raise ValueError("ICL index is not the known 1-based pose pairing")
        pairs.append((i,i,0.))
    return pairs, poses, poses.copy(), S, dict(association="published pose id 1..1508, seconds=id/30",
             unposed_indices=[0], relative_translation_abs_max_m=et, relative_rotation_abs_max=er,
             source="ICL-NUIM global POV [R|t]", camera_flip=F.tolist(), original_fy=-480.,
             distortion="pinhole", units="metres")


def associate(scene, raw):
    import numpy as np
    streams = indices(scene, raw)
    make = {"fr3":fr3_poses, "icl":icl_poses}[scene]
    pairs, color, depth, S, report = make(raw,streams)
    fx,fy,cx,cy = K_DEFAULT[scene]
    K = np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    start, end = [streams["rgb"][pairs[k][0]][0] for k in [0,-1]]
    rows = []
    for i,j,gap in pairs:
        a,r = streams["rgb"][i]
        b,d = streams["depth"][j]
        rows.append(dict(raw_index=i,depth_index=j,rgb=r,depth=d,rgb_s=a,depth_s=b,pose_gap_s=gap,
                         group=split_pair(a,b,start,end)))
    for key in ("rgb","depth","rgb_s","depth_s"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated {key} in input pairs")
    groups = {role:[i for i,r in enumerate(rows) if r["group"]==role]
              for role in ["build","buffer","dev","confirm"]}
    train = evenly(groups["build"],362)
    query = {k:evenly(groups[k],40) for k in ["dev","confirm"]}
    if len(train) < 96 or any(not len(ids) for ids in query.values()):
        raise ValueError("Insufficient construction or query coverage")
    for k, ids in query.items():
        for i in ids:
            distance = np.linalg.norm(color[train,:3,3]-color[i,:3,3], axis=1)
            r = color[train,:3,:3].transpose(0,2,1) @ color[i,:3,:3]
            angle = np.rad2deg(np.arccos(np.clip((np.trace(r,axis1=1,axis2=2)-1)*.5,-1,1)))
            j = int(np.argmin(distance))
            rows[i].update(nearest_train_frame=j, nearest_distance_m=float(distance[j]),
                           angle_to_nearest_deg=float(angle[j]), min_angle_deg=float(angle.min()))
    report.update(indexed={k:len(v) for k,v in streams.items()}, valid_pairs=len(rows), start_s=start, end_s=end,
                  guard_s=GUARD_S, intervals=WINDOWS, groups=dict(Counter(r["group"] for r in rows)),
                  counts=dict(train=len(train), mapping=len(groups["build"]), **{k:len(v) for k,v in query.items()}),
                  skew_s=np.quantile([abs(r["depth_s"]-r["rgb_s"]) for r in rows],[.5,.95,1]).tolist(),
                  K=K.tolist(), depth="uint16 optical z, 0 invalid, units per metre 5000")
    return K, S, rows, color, depth, train, np.array(groups["build"]), query, report


def save_rows(path, records):
    with path.open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for r in records for key in r)))
        writer.writeheader()
        writer.writerows(records)
