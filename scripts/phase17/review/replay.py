"""Offline comparison of independently generated arrays, estimates, renders and choices."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .commons import read, save, sha
from .process import isolate
from .source import E, R17


def fit_worker(out):
    files = {'/input/'+p.name: p for p in sorted((out/'fit_input').glob('*.npz'))}
    return completed(out/'fit', 'fit', files)


def completed(directory, mode, files, library=None):
    record = directory/'sealed.json'
    if not record.exists():
        return isolate(directory, mode, files, library)
    data = read(record)
    assert data['exit'] == 0 and data['trace_sha'] == sha(directory/'open.trace')
    assert data['inputs'] == {k: sha(v) for k,v in files.items()}
    assert data['outputs'] == {p.name: sha(p) for p in (directory/'products').iterdir()}
    for mod in data['modules']:
        reviewed = Path(__file__).with_name(mod)
        if reviewed.exists():
            assert data['modules'][mod] == sha(reviewed)
    if library:
        assert data['modules'][library.name] == sha(library)
    return data


def compare_estimate(expected, observed):
    maximum = 0.
    for k in ('status','matches','depth','points_sha','index_sha','inliers','inlier_fraction','ransac_inliers',
              'median_px','estimate_c2w'):
        if k not in expected and k not in observed:
            continue
        a, b = expected[k], observed[k]
        if isinstance(a, str):
            assert a == b, (k, a, b)
        else:
            diff = float(np.max(np.abs(np.asarray(a) - b)))
            assert diff <= 1e-9, (k, diff)
            maximum = max(maximum, diff)
    return maximum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    out = R17/'review'/args.run
    mapping = read(out/'mapping.json')
    fit = fit_worker(out)
    lib = out/'intersect.so'
    cpp = Path(__file__).with_name('intersect.cpp')
    if not lib.exists():
        subprocess.run(['g++', '-O3', '-fopenmp', '-shared', '-fPIC', '-std=c++17',
                        str(cpp), '-o', str(lib)], check=True)
    groups = {}
    for item in mapping:
        groups.setdefault(item['scene'], []).append(item)
    vis = {}
    summaries = []
    for i, (scene, items) in enumerate(groups.items()):
        assets = Path(scene)
        files = {'/input/scene/'+p: assets/p for p in ('appearance.png','survey_visual.usdc')}
        for item in items:
            stem = Path(item['packet']).stem
            fit_dir = out/'fit/products'
            rows = read(fit_dir/(stem+'.json'))
            delta = max(compare_estimate(a, b) for a,b in zip(item['expected'], rows, strict=True))
            item['max_pnp_error'] = delta
            clean = [{k: v for k,v in row.items() if k in ('rank','estimate_c2w','status','inliers','median_px')}
                     for row in rows]
            path = out/'visual_input'/(stem+'.json')
            save(path, clean)
            files.update({'/input/'+stem+'.png': Path(item['rgb']),
                          '/input/'+stem+'.npz': fit_dir/(stem+'.npz'), '/input/'+stem+'.json': path})
        run = out/('visual_%d' % i)
        vis[str(i)] = completed(run, 'visual', files, lib)
        for item in items:
            stem = Path(item['packet']).stem
            row = dict(batch=item['batch'], tag=item['tag'], q=item['q'], top5=item['top5'], case=stem,
                       fit=read(out/'fit/products'/(stem+'.json')), max_pnp_error=item['max_pnp_error'],
                       **read(run/'products'/(stem+'.json')))
            summaries.append(row)
    report = dict(independent=True, run=args.run, queries=len(mapping), candidates=5*len(mapping),
                  native='native raw worker stream before filtering', renderer='USD/O3D full image plus exhaustive double precision intersections for seven spatially distributed rays per solved estimate',
                  cases=summaries, fit_seal=sha(out/'fit/sealed.json'),
                  visual_seals=[sha(out/('visual_%d' % i)/'sealed.json') for i in range(len(vis))],
                  cpp=sha(cpp), library=sha(lib))
    save(E/'review'/(args.run+'.json'), report)
    final = out/'completed.json'
    report_sha = sha(E/'review'/(args.run+'.json'))
    if final.exists():
        assert read(final)['exit'] == 0 and read(final)['report'] == report_sha
    else:
        save(final, dict(time=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), cmd=sys.argv, exit=0,
                         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                         report=report_sha))
    print(report['queries'], report['candidates'], flush=True)

if __name__ == '__main__':
    main()
