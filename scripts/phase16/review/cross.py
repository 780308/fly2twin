"""Read archived query/gallery RGB and z again. Reconstruct every opaque cross input."""
from collections import Counter
from hashlib import sha256

import cv2
import numpy as np
from .common import A, EVIDENCE, K, LIST, OLD, Q, R, W, errors, publish, read, rgb, rows, sha, z
from .estimator import verify_fit, verify_z
from .permissions import anonymous

TOOLS = ('X','SIFT')
CASES = ('WWW','AWW','AAA','WAA')
LIB = {'A':A, 'W':W}


def digest(points):
    return sha256(points.astype('<f8').tobytes()).hexdigest()


def rank_ids(base, query_ids, gallery_ids):
    mapping = read(base/'ranks.json')
    qi, gi = mapping['opaque_q'], mapping['opaque_g']
    ranks = mapping['ranking']
    with (base/'rank/result').open('rb') as stream:
        raw, scores, ctrl = [np.load(stream, allow_pickle=False) for _ in range(3)]
        assert not stream.read(1)
    assert all(np.all(np.diff(vec) <= 0) for vec in scores)
    assert set(ranks) == set(query_ids) and all(len(set(seq)) == len(gi) for seq in ranks.values())
    assert all(ranks[query_ids[i]] == [gallery_ids[gi[j]] for j in seq] for i, seq in zip(qi, raw, strict=True))
    return ranks


def winner(attempts):
    chosen = [(r, a) for r, a in enumerate(attempts, 1) if a['status'] == 'SOLVED']
    return min(chosen, key=lambda v:(-v[1]['inliers'],v[1]['median_px'],v[0])) if chosen else (0,None)


def one(root, case, tool, cameras, truth, ranking):
    folder = root/(case+'_'+tool)
    match = folder/'match'
    sol = folder/'solve/pnp'
    idx = read(match/'index.json')
    seal = read(folder/'solve/seal.json')
    assert seal['matches'] == sha(match/'index.json') and seal['output'] == sha(sol/'result')
    assert idx['matches_sha'] == sha(match/'matches.npz') and idx['raw_sha'] == sha(match/'pixels/result')
    qids, gids = idx['q'], idx['g']
    lib = LIB[case[1]]
    depths = np.stack([z(LIB[case[2]], k) for k in gids])
    poses = np.stack([cameras[k]['c2w'] for k in gids])
    fits = read(sol/'result')['native']
    old_name = {'WWW':'W','AWW':'Wfix','AAA':'M90'}.get(case)
    if old_name:
        history = OLD/'formal_001/confirm'
        old_idx = read(history/'match'/(old_name+'_'+tool)/'index.json')
        assert all(old_idx[k] == idx[k] for k in ('q','g','order','slots','native','hashes'))
        old_sol = history/('solve' if case == 'WWW' else 'intervene')/(old_name+'_'+tool)/'pnp/result'
        old_fits = read(old_sol)['world' if case == 'AWW' else 'native']
    out = {}
    tally = Counter()
    with np.load(match/'matches.npz', allow_pickle=False) as archive:
        pp, n, slots, grid = [archive[k] for k in ('points','counts','slots','grid')]
    assert np.array_equal(slots, idx['slots'])
    order = np.asarray(idx['order'])
    q_slots = np.repeat(np.arange(len(qids)), 5)
    match_hash = anonymous(match/'pixels', (np.stack([rgb(Q,k) for k in qids]),
                           np.stack([rgb(lib,k) for k in gids]), np.column_stack((q_slots,slots.ravel()))[order]))
    pnp_hash = anonymous(sol, (pp, n, slots, K, poses, depths, np.empty(0), grid))
    start = 0
    for i, (qid, fit) in enumerate(zip(qids, fits, strict=True)):
        references = [gids[s] for s in slots[i]]
        assert references == ranking[qid][:5] and len(references) == 5
        if old_name:
            assert fit['attempts'] == old_fits[i]['attempts'] and fit['chosen'] == old_fits[i]['chosen']
        for j, (name, a) in enumerate(zip(references,fit['attempts'],strict=True)):
            size = n[i,j]
            pts = pp[start:start+size]
            start += size
            assert len(pts) == a['matches'] and digest(pts) == idx['hashes'][5*i+j]
            verify_z(pts, depths[slots[i,j]], a)
            verify_fit(pts, depths[slots[i,j]], poses[slots[i,j]], a)
            assert a['rank'] == j+1
            out[qid,name] = {k:v for k,v in a.items() if k != 'rank'} | dict(
                points_sha=idx['hashes'][5*i+j], raw=idx['native'][5*i+j])
        chosen, result = winner(fit['attempts'])
        assert chosen == fit['chosen']
        if result:
            d, a = errors(result['estimate_c2w'], truth[qid]['c2w'])
            tally['correct' if d <= .5 and a <= 30 else 'wrong'] += 1
            tally['severe'] += int(d > 1 or a > 60)
            tally['strict'] += int(d <= .05 and a <= 5)
        else:
            tally['no_pose'] += 1
    assert start == len(pp) and len(out) == 200
    return out, dict(tally={k:tally[k] for k in ('correct','wrong','no_pose','strict','severe')},
                     n=len(out),match_input_sha256=match_hash,pnp_input_sha256=pnp_hash)


def main():
    cv2.setNumThreads(4)
    root = R/'room/cross_001'
    cams = rows(LIST/'gallery_low.json')
    truth = rows(LIST/'confirm_low.json')
    report = {}
    for asset, lib in LIB.items():
        rank = root/'rank'/asset
        idx = read(rank/'ranks.json')
        q, g = sorted(truth), sorted(cams)
        opaque = anonymous(rank/'rank', (np.stack([rgb(Q,q[i]) for i in idx['opaque_q']]),
                                        np.stack([rgb(lib,g[i]) for i in idx['opaque_g']])))
        ranking = rank_ids(rank,q,g)
        for case in CASES:
            if case[0] != asset:
                continue
            for tool in TOOLS:
                _, result = one(root,case,tool,cams,truth,ranking)
                result['rank_input_sha256'] = opaque
                report[case+'_'+tool] = result
                print(case, tool, result['tally'], flush=True)
    other = read(EVIDENCE/'tables/cross.json')
    assert all([v['tally'][k] for k in other['fields']] == other['values'][name] for name,v in report.items())
    publish('cross',report)


if __name__ == '__main__':
    main()
