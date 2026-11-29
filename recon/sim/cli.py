# SPDX-License-Identifier: Apache-2.0
"""recon sim prepare | pairs | eval."""
import json
from pathlib import Path


def register(commands):
    p = commands.add_parser('sim', help='Evaluate a vision flight policy inside an exported scene')
    sub = p.add_subparsers(dest='sim_command', required=True)
    s = sub.add_parser('prepare', help='Prepare the flight domain from an export')
    s.add_argument('export', type=Path)
    s.add_argument('out', type=Path, help='scene .npz')
    s.add_argument('--ceiling-z', type=float, help='Synthetic ceiling height above the floor (m); default: top of the cloud')
    s.add_argument('--outdoor', action='store_true', help='Use only reconstructed points and a ground-supported active volume')
    s.add_argument('--assumed-scale', type=float, help='Sandbox metres per exported scene unit for uncalibrated outdoor exports')
    s.add_argument('--assumed-up', type=float, nargs=3, metavar=('X', 'Y', 'Z'), help='Declared outdoor sandbox up in export coordinates')
    s.add_argument('--assumption-source', help='Provenance of sandbox scale and up')
    s.add_argument('--height', type=float, default=1.2, help='Outdoor planning height above the fitted ground')
    s.add_argument('--max-altitude', type=float, default=3., help='Outdoor active altitude limit above fitted ground')
    s.add_argument('--ground-camera-ids', type=Path, help='JSON list of export frame IDs for the outdoor ground fit')
    s.add_argument('--seed', type=int, default=20261020)
    s = sub.add_parser('pairs', help='Sample start/goal pairs at flight height')
    s.add_argument('scene', type=Path)
    s.add_argument('out', type=Path, help='pairs .npz')
    s.add_argument('--count', type=int, default=50)
    s.add_argument('--seed', type=int, default=20261030)
    s.add_argument('--height', type=float, help='Indoor pair height (default 1.2 m); outdoor height is frozen by prepare')
    s.add_argument('--min-distance', type=float, default=6.)
    s.add_argument('--max-distance', type=float, default=20.)
    s.add_argument('--blocked-min', type=int, help='Pairs whose straight line is blocked; default: half')
    s.add_argument('--controls', action='store_true', help='Include separate outdoor held-in-domain, occupied-goal and boundary controls')
    s = sub.add_parser('eval', help='Fly every pair once with a DiffDrone-PyTorch3D policy')
    s.add_argument('scene', type=Path)
    s.add_argument('pairs', type=Path)
    s.add_argument('out', type=Path, help='output directory')
    s.add_argument('--diffdrone', type=Path, required=True, help='DiffDrone-PyTorch3D checkout')
    s.add_argument('--checkpoint', type=Path, required=True)
    s.add_argument('--checkpoint-sha256', help='Verify checkpoint SHA-256 before loading')
    s.add_argument('--steps', type=int, default=200)
    s.add_argument('--seed', type=int, default=20261020)
    s.add_argument('--limit', type=int)
    s.add_argument('--save-depth', action='store_true', help='Also store every 48x64 policy depth frame')


def _load(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def dispatch(args):
    import numpy as np
    from . import scene as S
    if getattr(args, 'out', None) and any(Path(p).resolve() == args.out.resolve() for p in
                                          (getattr(args, k, None) for k in ('export', 'scene', 'pairs')) if p):
        raise ValueError('Output must not overwrite an input')
    if args.sim_command == 'prepare':
        if args.outdoor:
            from . import outdoor
            if args.ceiling_z is not None:
                raise ValueError('Outdoor mode has no ceiling')
            result = outdoor.prepare(args.export, args.seed, assumed_scale=args.assumed_scale,
                                     up_export=args.assumed_up, assumed_source=args.assumption_source,
                                     height=args.height, max_altitude=args.max_altitude,
                                     ground_camera_ids=json.loads(args.ground_camera_ids.read_text())
                                     if args.ground_camera_ids is not None else None)
        else:
            if any(v is not None for v in (args.assumed_scale, args.assumed_up, args.assumption_source,
                                          args.ground_camera_ids)):
                raise ValueError('Sandbox assumptions and ground camera selection require --outdoor')
            result = S.prepare(args.export, args.ceiling_z, args.seed)
        report = json.loads(str(result['info']))
    elif args.sim_command == 'pairs':
        scene = _load(args.scene)
        distance_range = (args.min_distance, args.max_distance)
        if str(scene.get('mode')) == 'outdoor':
            from . import outdoor
            if args.height is not None and not np.isclose(args.height, scene['planning_height']):
                raise ValueError('Outdoor pair height is frozen by prepare')
            result = outdoor.sample_pairs(scene, args.count, args.seed, distance_range,
                                          args.blocked_min, controls=args.controls)
            main = result['pair_kind'] == 'qualified'
            accepted = int(main.sum())
            blocked = int(result['straight_blocked'][main].sum())
            report = dict(requested_pairs=args.count, qualified_pairs=accepted, straight_blocked=blocked,
                          requested_blocked=int(result['requested_blocked']),
                          controls=result['pair_kind'][~main].tolist(), proposals=int(result['proposals']),
                          rejected_unsupported_straight=int(result['rejected_unsupported_straight']),
                          candidate_endpoints=int(result['candidate_endpoints']),
                          all_unordered_combinations=int(result['all_unordered_combinations']),
                          same_component_combinations=int(result['same_component_combinations']),
                          eligible_clear=int(result['eligible_clear']), eligible_blocked=int(result['eligible_blocked']),
                          distance_range_m=list(distance_range), full_target=accepted == args.count and
                          blocked >= int(result['requested_blocked']))
        else:
            if args.controls:
                raise ValueError('Controls require an outdoor scene')
            result = S.sample_pairs(scene, args.count, args.seed, args.height if args.height is not None else 1.2,
                                    distance_range=distance_range, blocked_min=args.blocked_min)
            report = dict(pairs=len(result['starts']), straight_blocked=int(result['straight_blocked'].sum()),
                          proposals=int(result['proposals']), distance_m=[float(result['distances'].min()),
                                                                          float(result['distances'].max())])
    else:
        from .flight import evaluate, load_diffdrone
        agent = load_diffdrone(args.diffdrone, args.checkpoint, expected_sha256=args.checkpoint_sha256)
        summary, arrays = evaluate(_load(args.scene), _load(args.pairs), agent, args.steps, args.seed,
                                   args.limit, args.save_depth)
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / 'episodes.npz', **arrays)
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)
    print(json.dumps(report, indent=2))
