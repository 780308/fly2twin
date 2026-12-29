"""Re-solve the two prescribed spatial halves from raw old streams; score only fully held-out windows."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from .commons import array_sha, read, save, sha
from .fit import estimate, refilter
from .render import Renderer
from .source import E, R17
from .visual import BLOCKS, X, Y, b0, describe, field


def rebuild(packet, query_rgb, renderer, half):
    qdesc, texture = describe(query_rgb)
    rows, safe_masks, distances = [], [], []
    with np.load(packet, allow_pickle=False) as data:
        raw = np.split(data['points'], data['counts'].cumsum()[:-1])
        for j, (chunk, depth, ref) in enumerate(zip(raw, data['z'], data['poses'],strict=True)):
            points = refilter(chunk, 'X')
            u, v = points[:, :2].T
            full_ids = np.flatnonzero(((np.floor(u/160)+np.floor(v/120)) % 2) == half)
            row, uv, indices = estimate(points[full_ids], depth, ref, 'SIFT')
            hashes = {k: array_sha(full_ids[ids].astype('<i4')) for k, ids in indices.items()}
            row['rank'] = j+1
            row.update(indices_sha=hashes,index_sha=hashes['valid'])
            del row['points_sha']
            rows.append(row)
            if row['status'] == 'SOLVED':
                rgb, z, stats = renderer.render(row['estimate_c2w'])
                payload = field(qdesc,texture,rgb,z,uv)
                safe_masks.append(payload['safe'])
                distances.append(payload['errors'])
                row.update(render=stats)
    candidates = [r for r in rows if r['status']=='SOLVED']
    if not candidates:
        return dict(five=rows, scores=[], rank=0, B0=0)
    # Track the tile at every pixel of the evaluation support.
    tile_x = np.stack([(X+dx)//160 for dx in range(-9,9)])
    tile_y = np.stack([(Y+dy)//120 for dy in range(-9,9)])
    x, y = tile_x[0], tile_y[0]
    inside = (tile_x==x).all(axis=0)[None,:] & (tile_y==y).all(axis=0)[:,None]
    common = inside & (((x[None,:]+y[:,None]) % 2) != half) & np.logical_and.reduce(safe_masks)
    n = int(common.sum())
    cells = len(np.unique(BLOCKS[common]))
    scores = [dict(rank=r['rank'], d=float(np.median(d[common])) if n>=32 and cells>=4 else None,
                   mask=array_sha(common), n=n,cells=cells) for r,d in zip(candidates,distances,strict=True)]
    best = min(candidates,key=b0)['rank']
    rank = min(zip(scores,candidates),key=lambda pr:(pr[0]['d'],b0(pr[1])))[0]['rank'] if scores[0]['d'] is not None else best
    return dict(five=rows, scores=scores,rank=rank,B0=best)


def run(origin, out):
    selected = [c for c in read(origin/'mapping.json') if c['batch'] in ('dev','icl') and c['tag']=='AlexNet_V11_X']
    groups = {}
    for item in selected:
        groups.setdefault(item['scene'], []).append(item)
    rows = []
    for scene, items in groups.items():
        renderer = Renderer(scene, origin/'intersect.so')
        for item in items:
            rgb = cv2.imread(item['rgb'])[:, :, ::-1]
            both = [rebuild(origin/'fit_input'/item['packet'],rgb,renderer,half) for half in (0,1)]
            rows.append(dict(q=item['q'],batch=item['batch'],tag=item['tag'],top5=item['top5'], halves=both))
            print(item['batch'],item['q'],flush=True)
    save(out/'results.json', rows)


def compare(out, restore, vision):
    from .crosscheck import cache_json, get_fits
    diffs = []
    candidates = render_count = score_count = 0
    for case in read(out/'results.json'):
        q, batch = case['q'],case['batch']
        group = 'hall' if batch=='dev' else 'AlexNet_V11'
        src = R17/restore/batch/group
        vis = cache_json(R17/vision/batch/group/'features.json')
        matches = cache_json(src/'candidates.json')
        support = get_fits(src/'pnp/support.jsonl.gz')
        for h, independent in enumerate(case['halves']):
            tag = case['tag']+'_half'+str(h)
            current = matches[tag][q]
            assert [r['g'] for r in current] == case['top5']
            for r, ref in zip(current,independent['five'],strict=True):
                candidates += 1
                auth = support[r['slot']][h+1]
                for name in ('valid','initial','final'):
                    assert array_sha(np.array(auth[name],dtype='<i4')) == ref['indices_sha'][name]
                for name in ['status','index_sha','inliers','depth','matches','ransac_inliers','median_px','inlier_fraction','estimate_c2w']:
                    if name not in r and name not in ref:
                        continue
                    if isinstance(r[name],str):
                        assert r[name] == ref[name]
                    else:
                        assert np.allclose(r[name], ref[name], rtol=0,atol=1e-9)
                if r['status']=='SOLVED':
                    rec = vis[tag][q]['five'][r['rank']-1]['render'][0]
                    assert all(rec[k]==ref['render'][k] for k in ('rgb','z','hit'))
                    render_count += 1
            if independent['rank']:
                actual = vis[tag][q]['A'][0]['scores']['V-common']
                for v, ref in zip(actual,independent['scores'],strict=True):
                    assert all(v[k]==ref[k] for k in ('n','cells','mask'))
                    if v['d'] is None:
                        assert ref['d'] is None
                    else:
                        error = abs(v['d']-ref['d'])
                        assert error < 1e-12
                        diffs.append(error)
                    score_count += 1
    return dict(candidates=candidates,renders=render_count,window_masks=score_count,
                max_score_error=max(diffs,default=0),raw_receipt_sha=sha(out/'results.json'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--origin',default='old_001')
    parser.add_argument('--compare',nargs=2)
    args=parser.parse_args()
    out=R17/'review'/args.run
    if args.compare:
        result=compare(out,*args.compare)
        save(E/'review'/(args.run+'.json'),result)
        print(result)
    else:
        out.mkdir(exist_ok=True,parents=True)
        run(R17/'review'/args.origin,out)

if __name__=='__main__':
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    main()
