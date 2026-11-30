"""Run the frozen branch GLOMAP on Truck and adapt its native model to training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import pycolmap as pc

from recon.video.sfm import main as sfm


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def summarize(x):
    return dict(zip(['min', 'median', 'p90', 'max'], np.percentile(x, [0, 50, 90, 100]).tolist()))


def align_centers(reference, estimate, train, test, source='B'):
    """Proper Sim(3) fit from B working coordinates to A with training camera centres."""
    x, y = estimate[:, :3, 3], reference[:, :3, 3]
    mx, my = x[train].mean(0), y[train].mean(0)
    xc, yc = x[train] - mx, y[train] - my
    u, sigma, vt = np.linalg.svd(yc.T @ xc)
    d = np.array([1., 1., np.sign(np.linalg.det(u @ vt))])
    rotation = (u * d) @ vt
    scale = float((sigma * d).sum() / np.square(xc).sum())
    t = my - scale * (rotation @ mx)
    error = np.linalg.norm(scale * x @ rotation.T + t - y, axis=1)
    relative = np.transpose(reference[:, :3, :3], (0, 2, 1)) @ rotation @ estimate[:, :3, :3]
    angles = np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return dict(from_system=source + '_work', to_system='A_work', fit='training camera centres only',
                scale=scale, rotation=rotation.tolist(), translation=t.tolist(),
                train_center_error_work_units=summarize(error[train]),
                development_center_error_work_units=summarize(error[test]),
                train_orientation_error_degrees=summarize(angles[train]),
                development_orientation_error_degrees=summarize(angles[test]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=['B', 'C', 'C-stills', 'D'], required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--reference', type=Path, help='prepared A for B')
    parser.add_argument('--timestamps', type=Path, help='decoded PTS ledger for C')
    parser.add_argument('--database-from', type=Path, help='reuse one verified database for incremental mapping repair')
    parser.add_argument('--pilot', type=int, default=0, help='use first N consecutive frames')
    parser.add_argument('--features', type=int, default=2048)
    parser.add_argument('--edge', type=int, default=960)
    parser.add_argument('--overlap', type=int, default=8)
    parser.add_argument('--loop-pairs', type=int, default=120)
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--adapt-only', action='store_true')
    args = parser.parse_args()
    distorted = args.route in ('C', 'C-stills')
    run, images = args.run.resolve(), args.images.resolve()
    run.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in images.iterdir() if p.suffix.lower() in ('.jpg','.png','.jpeg')),
                   key=lambda p: int(p.stem))
    if args.pilot:
        files = files[:args.pilot]
        pilot = run / 'input'
        pilot.mkdir(exist_ok=True)
        for p in files:
            name = pilot / p.name
            if not name.exists():
                name.symlink_to(p)
        images = pilot
    ids = [int(p.stem) for p in files]
    if not files or len(set(ids)) != len(files):
        raise ValueError('No unique input views')
    train, dev = [ids[i] for i in range(len(ids)) if i%8 != 7], ids[7::8]
    if args.reference and not args.pilot:
        selection = read(args.reference / 'selection.json')
        if selection['train_frame_ids'] != train or selection['test_indices'] != list(range(7,len(ids),8)):
            raise ValueError('B must start from every A ID in the same order')
    if not args.adapt_only:
        if (run / 'database.db').exists():
            raise FileExistsError('Use a fresh run for a new SfM configuration, or --adapt-only for a completed model')
        flags = ['--out', str(run), '--images',str(images),'--keep',str(images),
                 '--sfm-mode','incremental' if args.route=='D' or args.database_from else 'global',
                 '--camera-model','SIMPLE_RADIAL' if distorted else 'PINHOLE',
                 '--overlap',str(args.overlap),'--loop-keyframes','36',
                 '--loop-max-pairs',str(args.loop_pairs),'--max-features',str(args.features),
                 '--max-image-size',str(args.edge),'--cpu-mapping','--threads',str(args.threads),'--model-only']
        if args.route == 'D' or args.database_from:
            if not args.database_from:
                raise ValueError('D requires the same feature and verified-pair database as B')
            shutil.copyfile(args.database_from,run/'database.db')
            with (run/'database.db').open('rb') as stream:
                fingerprint=hashlib.file_digest(stream,'sha256').hexdigest()
            write(run/'database_identity.json',dict(source=str(args.database_from.resolve()),sha256=fingerprint))
            flags += ['--reuse-database','--fix-principal-point']
        write(run/'protocol.json',dict(route=args.route,cli=flags,input_ids=ids,original_train_ids=train,
                                      original_development_ids=dev))
        sfm(flags)
    report = read(run/'sfm.json')
    rec = pc.Reconstruction(run/'shared')
    registered = {int(Path(rec.images[i].name).stem) for i in rec.reg_image_ids()}
    connection = sqlite3.connect(f'file:{run}/database.db?mode=ro', uri=True)
    with connection:
        feature_rows = [v for (v,) in connection.execute('SELECT rows FROM keypoints')]
        pairs = [v for (v,) in connection.execute('SELECT rows FROM two_view_geometries')]
    connection.close()
    checks = dict(sfm_images=len(files), registered=len(registered), models=report['models'],
                  original_train=len(train), registered_train=len(registered.intersection(train)),
                  original_dev=len(dev), registered_dev=len(registered.intersection(dev)),
                  missing_ids=sorted(set(ids) - registered), all_registered=registered==set(ids),
                  cameras=[dict(model=c.model_name, resolution=[c.width,c.height],params=c.params.tolist())
                           for c in rec.cameras.values()],
                  keypoints_per_frame=summarize(feature_rows),
                  verified_pairs_ge15=sum(n >= 15 for n in pairs), pairs_in_database=len(pairs),
                  inliers_per_verified_pair=summarize([n for n in pairs if n>=15]),
                  points=rec.num_points3D(), track_length=summarize([p.track.length() for p in rec.points3D.values()]))
    write(run/'registration.json', checks)
    if args.pilot or not args.prepared:
        print(json.dumps(checks), flush=True)
        return
    if not checks['all_registered']:
        raise RuntimeError(f'Original denominator failed. See {run}/registration.json')
    model_path = run / 'shared'
    raw_images = images
    if distorted:
        if args.route == 'C' and not args.timestamps:
            raise ValueError('C requires original decoded PTS')
        if args.route == 'C-stills' and args.timestamps:
            raise ValueError('C-stills must preserve its independent sequence without decoded video PTS')
        undistorted = run / 'colmap_undistorted'
        if not (undistorted / 'sparse' / 'images.bin').exists():
            pc.undistort_images(undistorted, model_path, images, num_threads=args.threads)
        images, model_path = undistorted / 'images', undistorted / 'sparse'
        new_model = pc.Reconstruction(model_path)
        write(run/'undistortion.json',dict(source=str(raw_images),output_images=str(images),
              input_model=str(run/'shared'),output_model=str(model_path),
              method='pycolmap.undistort_images; blank_pixels=0, bilinear remap',
              input_camera=checks['cameras'],
              output_camera=[dict(model=c.model_name,params=c.params.tolist(),resolution=[c.width,c.height])
                             for c in new_model.cameras.values()]))
    target = args.prepared
    if args.route == 'C-stills':
        target = args.prepared.with_name('.' + args.prepared.name + '-stage')
        if args.prepared.exists():
            raise FileExistsError(f'Use a new prepared folder: {args.prepared}')
    prepare = [sys.executable,'-m','scripts.truck.input_prepare','--model',str(model_path),
               '--images',str(images),'--output',str(target),'--version',args.route if distorted else 'B']
    if args.route=='C':
        prepare += ['--timestamps',str(args.timestamps)]
    elif args.reference:
        prepare += ['--selection',str(args.reference / 'selection.json')]
    subprocess.run(prepare,check=True)
    if args.route == 'C-stills':
        # Record both the raw sample and its undistorted pixels before publishing.
        frame_map = target / 'frame_map.csv'
        with frame_map.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            original = raw_images / row['source_name']
            row['sampled_image_path'] = str(original)
            with original.open('rb') as stream:
                row['sampled_image_sha256'] = hashlib.file_digest(stream,'sha256').hexdigest()
            row['preprocessing'] = 'Official sampled JPEG; COLMAP undistort_images on estimated shared SIMPLE_RADIAL model'
        temp = frame_map.with_suffix('.partial')
        with temp.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(frame_map)
        target.rename(args.prepared)
    if args.route in ('B','D') and args.reference:
        with np.load(args.reference / 'cameras.npz') as a, np.load(args.prepared / 'cameras.npz') as b:
            if not np.array_equal(a['frame_ids'],b['frame_ids']):
                raise ValueError('A/B frame identity mismatch')
            alignment = align_centers(a['c2w'],b['c2w'],selection['train_indices'],selection['test_indices'],args.route)
        ma, mb = [read(d/'manifest.json') for d in [args.reference,args.prepared]]
        checks['same_resolution']=ma['resolution']==mb['resolution']
        checks['same_rgb_files']=sum(Path(ar['path']).resolve()==Path(br['path']).resolve()
                                     for ar,br in zip(ma['frames'],mb['frames']))
        hashes = []
        for folder in (args.reference, args.prepared):
            with (folder / 'frame_map.csv').open(newline='') as stream:
                hashes.append({int(row['frame_id']):row['image_sha256'] for row in csv.DictReader(stream)})
        checks['same_rgb_hashes']=sum(hashes[0][frame] == hashes[1][frame] for frame in ids)
        if not checks['same_resolution'] or checks['same_rgb_hashes']!=len(ids):
            raise ValueError('A and B do not have identical RGB and image grids')
        write(run/f'{args.route}_to_A.json',alignment)
        write(run/'registration.json',checks)


if __name__=='__main__':
    main()
