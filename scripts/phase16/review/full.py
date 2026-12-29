"""Independent verification of shard parents, anonymous transport, z identity, direct runs and full coverage."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import subprocess
from hashlib import sha256

import cv2
import numpy as np

from .common import A, EVIDENCE, K, LIST, OLD, Q, R, REPO, correct, fingerprint, publish, read, rgb, rows, sha, z
from .cross import digest, winner
from .estimator import verify_fit, verify_z
from .permissions import anonymous

@lru_cache(maxsize=4096)
def code_hash(name, commit):
    if name.startswith('kornia/'):
        return sha(OLD.parent/'tools'/name)
    path = 'scripts/'+name
    body = subprocess.check_output(['git','show',commit+':'+path], cwd=REPO)
    return sha256(body).hexdigest()


def receipt(root, stage):
    rec = read(root/(stage+'.receipt.json'))
    parents = rec['parents']
    assert rec['status'] == 'complete' and rec['identity'] == fingerprint(parents)
    assert parents['development'] == sha(EVIDENCE/'locks/development.json')
    assert parents['protocol'] == sha(EVIDENCE.parent/'protocol.md')
    actual = {str(f.relative_to(root/stage)):sha(f) for f in (root/stage).rglob('*') if f.is_file()}
    assert rec['files'] == actual and rec['digest'] == fingerprint(actual)
    for name, digest in parents['params']['code'].items():
        assert code_hash(name, rec['git']['head']) == digest, name
    return rec


def roster(records, wanted):
    actual = [(r['q'], r['g']) for r in records]
    if set(actual) != set(wanted) or len(actual) != len(set(actual)):
        raise ValueError('Incomplete, duplicate or off-roster candidate set')


def check_depth(row, name, hashes):
    if row['depth_id'] != 'A' or row['z_sha'] != hashes[name]:
        raise ValueError('Unknown or substituted depth')


def shard(path, qids, cameras, query, tool, split):
    m, s = (receipt(path,t) for t in ('match','solve'))
    mp, sp = (entry['parents']['params'] for entry in (m,s))
    assert all(params['scene']=='room' and params['split']==split and params['local_rgb']=='A'
               and params['tool']==tool for params in (mp,sp))
    assert sp['match']==m['digest'] and sp['match_identity']==m['identity']
    assert sp['poses']==sha(LIST/'gallery_low.json') and sp['depth']=='A'
    gids = sorted(cameras)
    expected = list(product(qids, gids))
    assert list(map(tuple, mp['requested']))==expected
    assert mp['q']=={k:sha(query/'rgb'/(k+'.png')) for k in qids}
    assert mp['g']=={k:sha(A/'rgb'/(k+'.png')) for k in gids}
    zhash = {k:sha(A/'z'/(k+'.npy')) for k in gids}
    assert sp['z'] == zhash
    index = read(path/'match/index.json')
    fits = read(path/'solve/pnp/result')
    records = read(path/'solve/pairs.json')
    roster(records, expected)
    assert len(fits) == len(expected)
    order, qs, gs = np.asarray(index['order']), index['q'], index['g']
    assert sorted(qs) == qids and sorted(gs) == gids
    rng = np.random.default_rng(mp['seed'])
    assert qs == rng.permutation(qids).tolist() and gs == rng.permutation(gids).tolist()
    assert np.array_equal(order, rng.permutation(len(expected)))
    slots = np.asarray([[qs.index(q),gs.index(g)] for q,g in expected])
    assert np.array_equal(slots[order], index['opaque'])
    streams = [anonymous(path/'match/pixels', (np.stack([rgb(query,k) for k in qs]),
                      np.stack([rgb(A,k) for k in gs]), slots[order]))]
    poses = np.stack([cameras[k]['c2w'] for k in gs])
    depth = np.stack([z(A,k) for k in gs])
    with np.load(path/'match/matches.npz',allow_pickle=False) as archive:
        pp, counts, chosen = [archive[k] for k in ('points','counts','slots')]
    assert np.array_equal(chosen, slots[:,1])
    streams.append(anonymous(path/'solve/pnp', (pp, counts, chosen, K, poses, depth)))
    with (path/'match/pixels/result').open('rb') as f:
        raw, native_counts, times, usage = (np.load(f,allow_pickle=False) for _ in range(4))
        assert not f.read(1)
    pieces = np.split(raw,np.cumsum(native_counts)[:-1])
    inverse = np.argsort(order)
    start = 0
    for i, (row, item, fit, (q, g)) in enumerate(zip(records,index['pairs'],fits,expected,strict=True)):
        assert (row['q'], row['g']) == (q, g)
        assert all(row[k] == v for k,v in item.items()) and all(row[k] == v for k,v in fit.items())
        assert row['q_sha'] == mp['q'][q] and row['g_sha'] == mp['g'][g]
        assert row['K_sha'] == fingerprint(K.tolist()) and row['pose_sha'] == fingerprint(cameras[g]['c2w'])
        assert row['model'] == mp['model'] and mp['model'] == sp['model']
        check_depth(row, g, zhash)
        data = pp[start:start+counts[i]]
        start += counts[i]
        assert row['matches'] == len(data) and digest(data) == row['points_sha']
        native = pieces[inverse[i]]
        assert sha256(native.tobytes()).hexdigest() == row['native_sha'] and len(native) == row['raw']
        verify_z(data, depth[chosen[i]], row)
        if i % 67 == 0 or (g.endswith('00_h018') and q==qs[0]):
            verify_fit(data, depth[chosen[i]], poses[chosen[i]], row)
    assert start == len(pp)
    return records, streams


def compare_direct(bank, root, kind, tool):
    path = root/(kind+'_'+tool)
    idx = read(path/'match/index.json')
    rows_ = read(path/'solve/pnp/result')['native']
    total = 0
    for i,(qid, slots, fits) in enumerate(zip(idx['q'],idx['slots'],rows_,strict=True)):
        for j,(slot,a) in enumerate(zip(slots,fits['attempts'],strict=True)):
            row = bank[qid,idx['g'][slot]]
            assert row['points_sha'] == idx['hashes'][5*i+j] and row['raw'] == idx['native'][5*i+j]
            assert all(a[k] == row[k] for k in a if k != 'rank')
            total += 1
    assert total == 200
    return total


def negative_checks(bank, path):
    sample = list(bank.values())[:3]
    wanted = [(r['q'],r['g']) for r in sample]
    path.mkdir(parents=True,exist_ok=True)
    import json
    corrupt = dict(missing=sample[:-1], duplicate=sample+[sample[-1]],
                   wrong_roster=[sample[0]|{'g':'g999_h018'},*sample[1:]],
                   wrong_depth=[sample[0]|{'z_sha':'0'*64},*sample[1:]])
    outcome = {}
    for case, bad in corrupt.items():
        f = path/(case+'.json')
        f.write_text(json.dumps(bad))
        loaded = read(f)
        try:
            roster(loaded, wanted)
            for r in loaded:
                check_depth(r,r['g'],{j['g']:j['z_sha'] for j in sample})
        except ValueError as e:
            outcome[case] = str(e)
        else:
            raise AssertionError(f'Accepted {case}')
    return outcome


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tool', required=True, choices=['X','SIFT'])
    ap.add_argument('--run', default='dev_001')
    ap.add_argument('--split', default='dev', choices=['dev','confirm'])
    args=ap.parse_args()
    cv2.setNumThreads(4)
    cams = rows(LIST/'gallery_low.json')
    plan=read(EVIDENCE/'locks/development.json')['room']
    if args.split=='dev':
        query=Q
        qids=plan['query']
    else:
        # Require auditable, already-scored confirmation before opening released observations.
        from .confirmation import authorized_scored
        query,qids=authorized_scored(args.run)
    data = []
    traces = {}
    root=R/'room'/args.run/'full'/args.tool
    for n in range(4):
        records, streams = shard(root/f'shard_{n}', qids[n*10:n*10+10], cams, query, args.tool, args.split)
        data.extend(records)
        traces[n] = streams
        print(args.tool, n, len(records), flush=True)
    roster(data, list(product(qids,cams)))
    bank = {(r['q'],r['g']):r for r in data}
    report = dict(split=args.split, tool=args.tool,pairs=len(data), rebuilt_streams=traces,
                  z_index_verified=len(data),status_counts=Counter(r['status'] for r in data),
                  input_faults=negative_checks(bank,R/'review'/(args.run+'_'+args.tool+'_faults')))
    if args.split=='dev':
        report['direct_comparisons']={t:compare_direct(bank,R/'room/cross_001',t,args.tool) for t in ('AAA','WAA')}
        truth = rows(LIST/'confirm_low.json')
        ranks=read(R/'room/cross_001/rank/A/ranks.json')['ranking']
        unique=recall=selected=0
        for q in qids:
            all_ok={g for g in cams if correct(bank[q,g],truth[q]['c2w'])}
            top=ranks[q][:5]
            unique+=bool(all_ok)
            recall+=bool(all_ok & set(top))
            _, attempt=winner([bank[q,g] for g in top])
            selected+=bool(attempt and correct(attempt,truth[q]['c2w']))
        report['V00_N_U_R_C']=[len(qids),unique,recall,selected]
    publish(args.run+'_full_'+args.tool,report)


if __name__ == '__main__':
    main()
