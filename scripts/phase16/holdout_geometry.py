"""Seal forty geometry-only query poses in an isolated process without producing RGB or z."""

import argparse
from itertools import combinations, product
from pathlib import Path
import resource
from time import perf_counter

from scripts.phase12.runtime import read, sha, write
from .gallery_sandbox import run_isolated


SEED = 16040
LENGTHS_M = (1.20, .90, .60)
LATERAL_M = (.20, .35, .50, -.20, -.35, -.50)
LONGITUDINAL_M = (-.10, 0., .10)
YAW_STAGES_DEG = ((0,), (-15, 15, -22.5, 22.5, -45, 45, -90, 90, 180))
NEAR_DUP_M, NEAR_DUP_DEG = .05, 5.
GALLERY_M, GALLERY_DEG = .50, 30.
NEW_STEP_M, NEW_ROUTE_GAP_M = .06, 1.
FILES = ('lock.json', 'build.json', 'confirm.json', 'gallery_low.json')


def compare_poses(rows, reference):
    import numpy as np
    from scipy.spatial.distance import cdist

    a = np.asarray([r['c2w'] for r in rows])
    b = np.asarray([r['c2w'] for r in reference])
    distance = cdist(a[:, :3, 3], b[:, :3, 3])
    trace = np.einsum('nij,mij->nm', a[:, :3, :3], b[:, :3, :3])
    rotation = np.rad2deg(np.arccos(np.clip((trace - 1.) / 2., -1, 1)))
    return distance, rotation


def geometry(source, lists, out):
    import numpy as np
    from scripts.phase14.poses import K, camera
    from scripts.phase14.roster import distance as segment_distance
    from scripts.phase15.room import validate_frames
    from scripts.phase15.room_geometry import CAMERA_NEAR_SPHERE_M, Footprint, room_spec
    from scripts.phase15.room_sensor import Room, SCENE, SHA256

    t0 = perf_counter()
    lock = read(lists / 'lock.json')
    if lock['scene'] != SCENE or lock['glb_sha256'] != SHA256:
        raise ValueError('Wrong historical geometry lock')
    parents = {name: sha(lists / name) for name in FILES}
    for name in FILES[1:]:
        if parents[name] != lock['files'][name]:
            raise ValueError(f'Historical pose list no longer matches its lock: {name}')
    build, old, gallery = (read(lists / name) for name in FILES[1:])
    for plan in (build, old, gallery):
        validate_frames(plan, plan['frames'])
    build, old, gallery = (plan['frames'] for plan in (build, old, gallery))
    if (len(build), len(old), len(gallery)) != (724, 80, 96):
        raise ValueError('Historical camera budget changed')
    reference = build + old + gallery
    if len({r['id'] for r in reference}) != len(reference):
        raise ValueError('Historical camera IDs are ambiguous')
    room = Room(source, color=False)
    footprint = Footprint(room)
    rng = np.random.Generator(np.random.PCG64(SEED))
    selected, visited = [], []
    for segment in range(4):
        old_low = sorted((r for r in old if r['segment'] == f'confirm{segment}' and r['height_m'] == .18),
                         key=lambda r: r['id'])
        nearby = [r for r in gallery if r['segment'] in {f'anchor{i:02d}' for i in range(3*segment, 3*segment+3)}]
        if len(old_low) != 10 or len(nearby) != 24 or len({r['yaw_deg'] for r in old_low}) != 1:
            raise ValueError(f'Unexpected old route or gallery anchors in segment {segment}')
        start, end = (np.array(old_low[i]['base_xy_m']) for i in (0, -1))
        direction = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-direction[1], direction[0]])
        center = (start + end) / 2
        anchor_delta = np.mean([r['base_xy_m'] for r in nearby], axis=0) - center
        if anchor_delta @ normal < 0:
            normal = -normal
        ordered = []
        for yaws, length, lateral in product(YAW_STAGES_DEG, LENGTHS_M, LATERAL_M):
            batch = list(product(LONGITUDINAL_M, yaws))
            ordered.extend((length, lateral, *batch[i]) for i in rng.permutation(len(batch)))
        best = None
        for ordinal, (length, lateral, longitudinal, heading) in enumerate(ordered):
            midpoint = center + lateral * normal + longitudinal * direction
            ends = midpoint + np.array([-.5, .5])[:, None] * length * direction
            yaw = (old_low[0]['yaw_deg'] + heading) % 360
            sweep = np.linspace(*ends, 121)
            xy = np.linspace(*ends, 10)
            rows = [camera(f'new{segment}_{i:02d}', f'new{segment}', point, yaw, 18, (10*segment+i)/30)
                    for i, point in enumerate(xy)]
            center_xyz = np.asarray([r['c2w'] for r in rows])[:, :3, 3]
            clearance = room.clearance(center_xyz)
            d, a = compare_poses(rows, reference)
            gdist, grot = d[:, -len(gallery):], a[:, -len(gallery):]
            qualify = (gdist <= GALLERY_M) & (grot <= GALLERY_DEG)
            covered = int(qualify.any(axis=1).sum())
            checks = {
                'supported_floor_and_body_sweep': footprint.allows(sweep),
                'camera_near_volume_clear': clearance.min() >= CAMERA_NEAR_SPHERE_M,
                'separated_from_historical_poses': not ((d < NEAR_DUP_M) & (a < NEAR_DUP_DEG)).any(),
                'sufficient_within_segment_spacing': np.linalg.norm(np.diff(center_xyz, axis=0), axis=1).min() >= NEW_STEP_M,
                'separated_new_segments': all(segment_distance(ends, r['ends']) >= NEW_ROUTE_GAP_M for r in selected),
            }
            probe = dict(segment=f'new{segment}', ordinal=ordinal, length_m=length, lateral_m=lateral,
                         longitudinal_m=longitudinal, yaw_delta_deg=heading, gallery_covered=covered,
                         min_clearance_m=float(clearance.min()),
                         rejected=[name for name, ok in checks.items() if not ok])
            visited.append(probe)
            if probe['rejected'] or (best is not None and best['gallery_covered'] >= covered):
                continue
            best = probe | dict(ends=ends.tolist(), yaw_deg=yaw, frames=rows,
                                min_body_grid_clearance_m=float(footprint.cell_values(sweep, footprint.gap).min()),
                                per_frame=[dict(id=row['id'],
                                    qualified_gallery=[g['id'] for ok, g in zip(qualify[i], gallery, strict=True) if ok],
                                    clearance_m=float(clearance[i]),
                                    nearest={name: dict(distance_m=float(d[i, j]), id=reference[j]['id'],
                                                        rotation_deg=float(a[i, j]))
                                             for name, j in (
                                                 ('build', int(d[i, :len(build)].argmin())),
                                                 ('historical_query', len(build)+int(d[i, len(build):len(build)+len(old)].argmin())),
                                                 ('gallery', len(build)+len(old)+int(gdist[i].argmin())))})
                                    for i, row in enumerate(rows)])
            if covered >= 8:
                break
        if best is not None:
            selected.append(best)
    rows = [r for route in selected for r in route['frames']]
    route_pairs = [dict(a=a['segment'], b=b['segment'], gap_m=segment_distance(a['ends'], b['ends']))
                   for a, b in combinations(selected, 2)]
    joint = sum(route['gallery_covered'] for route in selected)
    if rows:
        design = room_spec(rows)
        validate_frames(design, [r | {'id': r['id'].replace('new', 'confirm', 1)} for r in rows])
        write(out / 'poses.json', design)
        (out / 'poses.json').chmod(0o600)
    write(out / 'geometry.json', {
        'status': 'PASS' if len(rows) == 40 and len(selected) == 4 and joint >= 32 else 'EXPLORATORY',
        'scene': SCENE, 'no_render': True, 'seed': SEED, 'rng': 'NumPy PCG64', 'raw_glb_sha256': SHA256,
        'historical_sha256': parents, 'poses_sha256': sha(out / 'poses.json') if rows else None,
        'new_pose_n': len(rows), 'eligible_gallery_n': joint, 'gallery_pose_n': len(gallery),
        'limits': {'near_duplicate_m': NEAR_DUP_M, 'near_duplicate_deg': NEAR_DUP_DEG,
                   'gallery_dist_m': GALLERY_M, 'gallery_angle_deg': GALLERY_DEG,
                   'min_intrastrand_spacing_m': NEW_STEP_M, 'min_new_route_gap_m': NEW_ROUTE_GAP_M,
                   'camera_near_clearance_m': CAMERA_NEAR_SPHERE_M, 'length_m': LENGTHS_M,
                   'lateral_m': LATERAL_M, 'longitudinal_m': LONGITUDINAL_M, 'yaw_delta_deg': YAW_STAGES_DEG},
        'selected': [{k: v for k, v in route.items() if k != 'frames'} for route in selected],
        'candidates_visited': visited, 'segment_distances': route_pairs, 'K': K.tolist(),
        'seconds': perf_counter() - t0, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    (out / 'geometry.json').chmod(0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--lists', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if (args.source, args.lists, args.out) != (Path('/input/room.glb'), Path('/input/lists'), Path('/output')):
            raise ValueError('Internal isolated geometry entry requires its designated mounts')
        geometry(args.source, args.lists, args.out)
    else:
        inputs = {'/input/room.glb': args.source}
        inputs.update({f'/input/lists/{name}': args.lists / name for name in FILES})
        run_isolated(args.out, 'scripts.phase16.holdout_geometry',
                     ['--source', '/input/room.glb', '--lists', '/input/lists', '--out', '/output', '--worker'], inputs)
        info = read(args.out / 'geometry.json')
        print(info['status'], info['new_pose_n'], info['eligible_gallery_n'], info['poses_sha256'])


if __name__ == '__main__':
    main()
