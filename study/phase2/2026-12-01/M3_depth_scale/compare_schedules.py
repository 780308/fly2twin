"""Summarize the original predictions, scale solves and the common laser scorer."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = REPO.parent / 'fly2twin_work'
ROOT = WORK / 'phase2_20261201'
ARMS = ('trajectory', 'shared', 'revisit')


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(schedules, output):
    output.mkdir(exist_ok=True)
    windows, edges, changes, rounds, geometry, issues = [], [], [], [], [], []
    cameras = np.load(WORK / 'data/prepared/D/cameras.npz')
    centers = dict(zip(cameras['frame_ids'], cameras['c2w'][:, :3, 3]))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), constrained_layout=True)
    for name in schedules:
        root = ROOT / ('m3_w3_cpu_03' if name == 'W3' else 'm3_windows_cpu_02')
        scores = {'W1': ROOT/'m3_w1_geometry_01/results', 'W2': ROOT/'m3_w2_geometry_03',
                  'W3': root/'geometry'}[name]
        wm = read(root/name/'windows.json')
        gc = read(scores/'geometry.json')['arms']
        with (scores/'coverage-per-frame.csv').open() as stream:
            coverage = list(csv.DictReader(stream))
        dev = {arm: {int(r['frame_id']): int(r['occupied_pixels']) for r in coverage
                     if r['arm']==arm and r['split']=='dev'} for arm in ARMS}
        worst = min(dev['revisit'], key=lambda fid:dev['revisit'][fid]-dev['shared'][fid])
        issues.append(dict(schedule=name,frame=worst,shared_pixels=dev['shared'][worst],revisit_pixels=dev['revisit'][worst],
                           pixel_difference=dev['revisit'][worst]-dev['shared'][worst]))
        for arm in ARMS:
            directory = root/f'{name}-{arm}'
            report, sc = read(directory/'report.json'), read(directory/'scale.json')
            perf = gc[arm]
            for w in wm['windows']:
                win = read(root/name/w['id']/'report.json')
                windows.append(dict(schedule=name, arm=arm, window=w['id'], members=' '.join(map(str,w['idx'])),
                         new_members=' '.join(map(str,w['new'])), seconds=win['forward_seconds'], rss_mib=win['cpu_max_rss_mib'],
                         allocated_mib=win['cuda_allocated_peak_mib'], reserved_mib=win['cuda_reserved_peak_mib'],
                         **sc['windows'][w['id']]))
            for edge in sc['shared_depth_edges']:
                edges.append(dict(schedule=name,arm=arm,**edge))
            counts = report['filter_counts']
            geometry.append(dict(schedule=name, arm=arm, points=report['points'],voxel=report['voxel_in_work_units'],
                       valid=counts['prior_pixels'], supported=counts['stride2_multiview_supported'],
                       candidates=counts['stride2_candidates'], cloud_crop=perf['cloud_points_in_crop'],laser=perf['reference_points'],
                       **{f'F{k}_pct':100*perf['metric_at_mm'][str(k)]['fscore'] for k in (5,10,20)},
                       pred_ref_p90_mm=1000*perf['pred_to_ref_q50_q90_m'][1],ref_pred_p90_mm=1000*perf['ref_to_pred_q50_q90_m'][1],
                       dev_coverage_pct=100*perf['dev_mean_pixel_coverage'],fusion_seconds=report['seconds']))
            if arm == 'revisit':
                for i,row in enumerate(report['revisit']['rounds']):
                    rounds.append(dict(schedule=name,iteration=i+1,**row))
                data=np.load(directory/'scales.npz')
                owners={r['id']:r['window'] for r in report['per_frame']}
                for fid, delta in zip(data['frame_ids'], data['revisit_log_scale']):
                    w=owners[int(fid)]
                    changes.append(dict(schedule=name,frame=int(fid), window=w, x=centers[fid][0],y=centers[fid][1],z=centers[fid][2],
                        prior_rms_work=sc['windows'][w]['trajectory_residual_after_solve_work'],log_delta=delta, correction=np.expm1(delta)))
                axes[0].plot([w['scale'] for w in sc['windows'].values()], '.-',label=name)
                axes[1].plot(data['frame_ids'],100*np.expm1(data['revisit_log_scale']),label=name,alpha=.85)
        for arm in ARMS:
            path=root/f'{name}-{arm}'/'fused.ply'
            (output/f'{name}-{arm}.ply').symlink_to(path)
    axes[0].set(xlabel='Window index', ylabel='Solved window scale (work units)')
    axes[1].set(xlabel='Truck camera frame',ylabel='Revisit scale correction (%)')
    for ax in axes: ax.grid(alpha=.22);ax.legend()
    fig.savefig(output/'scales.png',dpi=155)
    plt.close(fig)
    for filename,rows in [('windows',windows),('shared_edges',edges),('frame_corrections',changes),('revisit_rounds',rounds),
                          ('geometry',geometry),('coverage_losses',issues)]:
        write_csv(output/(filename+'.csv'),rows)
    (output/'vendor').symlink_to(REPO/'weekly/2026-11-29/vendor',target_is_directory=True)
    shutil.copyfile(HERE/'roam.html',output/'index.html')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('schedules',nargs='+',choices=('W1','W2','W3'))
    args=p.parse_args()
    compare(args.schedules,args.output)
