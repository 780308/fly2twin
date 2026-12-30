# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path
from .pipeline import run,STAGES


def main():
    p=argparse.ArgumentParser(description='Offline reconstruction and Gaussian splatting')
    commands=p.add_subparsers(dest='command',required=True)
    r=commands.add_parser('run')
    r.add_argument('--config',required=True,type=Path)
    stages = r.add_mutually_exclusive_group()
    stages.add_argument('--through', choices=STAGES, default='export')
    stages.add_argument('--only', choices=STAGES)
    r.add_argument('--repair', action='store_true', help='Recompute corrupt stages in new attempts')
    scene = commands.add_parser('inspect-scene', help='Reopen exported PLY and camera assets on CPU')
    scene.add_argument('scene', type=Path)
    ref=commands.add_parser('lidar-reference', help='Build clean global 5 cm Livox reference')
    ref.add_argument('--bag', required=True, type=Path)
    ref.add_argument('--out', required=True, type=Path)
    ref.add_argument('--lidar-topic', default='/livox/lidar')
    ref.add_argument('--odometry-topic', default='/Odometry')
    ref.add_argument('--body-from-lidar', type=Path, help='JSON rigid 4x4 T_BL (LiDAR to body)')
    dist=commands.add_parser('lidar-distance', help='Pooled nearest-reference distances, no alignment')
    dist.add_argument('--cloud', required=True, type=Path)
    dist.add_argument('--reference', required=True, type=Path)
    dist.add_argument('--out', required=True, type=Path)
    from .reel import cli as reel
    from .sim import cli as sim
    reel.register(commands)
    sim.register(commands)
    args=p.parse_args()
    if args.command in ('reel', 'sim'):
        try:
            (reel if args.command == 'reel' else sim).dispatch(args)
        except (ImportError, ValueError, RuntimeError, FileNotFoundError) as exc:
            p.error(str(exc))
        return
    if args.command == 'inspect-scene':
        import json
        from .io.scene import load_scene
        try:
            exported = load_scene(args.scene)
            points, _ = exported.points()
            print(json.dumps(dict(representation=exported.meta.get('representation', 'gaussians'),
                                  units=exported.meta['units'], points=len(points),
                                  gaussians=len(exported.gaussians.get('means', [])),
                                  train_cameras=len(exported.train_ids),
                                  test_cameras=0 if exported.test_ids is None else len(exported.test_ids))))
        except (OSError, ValueError, KeyError) as exc:
            scene.error(str(exc))
        return
    if args.command.startswith('lidar-'):
        import json
        from .evaluation.lidar import build_reference, distances
        try:
            if args.command == 'lidar-reference':
                transform = json.loads(args.body_from_lidar.read_text()) if args.body_from_lidar else None
                result = build_reference(args.bag, args.out, lidar_topic=args.lidar_topic,
                                         odometry_topic=args.odometry_topic, body_from_lidar=transform)
            else:
                if args.out.resolve() in (args.cloud.resolve(), args.reference.resolve()):
                    raise ValueError('Output must not overwrite input')
                result = distances(args.cloud, args.reference)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        except (ImportError, ValueError) as exc:
            p.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    try:
        from .config import load
        cfg = load(args.config)
        if args.repair:
            result = run(cfg, args.through, args.only, repair=True)
        else:
            result = run(cfg, args.through, args.only)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        r.error(str(exc))
    print(result)


if __name__=='__main__': main()
