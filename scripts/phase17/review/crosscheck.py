"""Join sealed outputs only after independent inference and check support, windows and decisions."""
import argparse
from functools import lru_cache
import gzip
import json
import numpy as np
from .commons import array_sha, fingerprint, read, save, sha
from .source import E, R17
from .visual import b0
from .replay import compare_estimate


@lru_cache(8)
def cache_json(path):
    return read(path)


@lru_cache(4)
def get_fits(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(s) for s in f]


def checked(five, support, features, review, corpus, tag):
    assert len(five) == len(features['five']) == 5
    assert [r['g'] for r in five] == review['top5'] == [r['g'] for r in features['five']]
    assert len(set(review['top5'])) == 5
    max_d = 0.
    counts = {'candidates': 0, 'supports': 0, 'poses': 0, 'renders': 0, 'mask_score_pairs': 0}
    for i, (r, displayed, ind) in enumerate(zip(five, features['five'], review['fit'], strict=True)):
        assert r['rank'] == displayed['rank'] == ind['rank'] == i+1
        assert all(displayed[k] == v for k,v in r.items()), 'Visual frame differs from the solved candidate'
        compare_estimate(r, ind)
        assert r['half'] == -1
        auth = support[r['slot']][0]
        compare_estimate(r, dict(auth, points_sha=r['points_sha']))
        assert fingerprint({k:auth[k] for k in ('valid','initial','final','xy')}) == r['support_sha']
        for key in ('valid','initial','final'):
            assert array_sha(np.asarray(auth[key],dtype='<i4')) == ind['indices_sha'][key], key
        assert array_sha(np.asarray(auth['xy'], dtype='<f8').reshape(-1,2)) == ind['uv_sha']['valid']
        counts['supports'] += 3
        counts['candidates'] += 1
        if ind['status'] == 'SOLVED':
            counts['poses'] += 1
            dr = displayed['render'][0]
            rr = review['render'][str(i+1)]
            for k in ('rgb','z','hit'):
                assert rr[k] == dr[k], (corpus, tag, review['q'], i, k)
            counts['renders'] += 1
    solved = [r for r in five if r['status'] == 'SOLVED']
    baseline = min(solved, key=b0, default=None)
    assert (baseline['rank'] if baseline else 0) == review['A']['B0']
    for strategy in ('A','B'):
        independent = review[strategy]
        if not baseline:
            assert not independent['scores'] and not (features[strategy] and features[strategy][0])
            continue
        expected = features[strategy][0]['scores']
        eligible = solved if strategy=='A' else [baseline]
        for method, actual in independent['scores'].items():
            checked_values = expected[method]
            assert len(eligible) == len(checked_values) == len(actual['candidates'])
            for s, v, candidate in zip(actual['candidates'],checked_values,eligible,strict=True):
                assert s['rank'] == candidate['rank']
                assert (s['windows'],s['blocks'],s['mask']) == (v['n'],v['cells'],v['mask']), (
                    corpus, tag, review['q'], strategy, method, candidate['rank'], s, v)
                assert (s['d'] is None) == (v['d'] is None)
                if s['d'] is not None:
                    err = abs(s['d']-v['d'])
                    assert err <= 1e-12, (corpus, tag, review['q'], strategy, method, err)
                    max_d = max(max_d, err)
                counts['mask_score_pairs'] += 1
            enough = all(s['d'] is not None for s in checked_values)
            expected_winner = min(zip(checked_values,eligible), key=lambda pair: (pair[0]['d'],b0(pair[1])))[1] if enough else baseline
            assert actual['rank'] == expected_winner['rank'] and actual['evidence'] == enough
    return counts, max_d


def main():
    parser = argparse.ArgumentParser()
    for arg in ('run','fits','visuals'):
        parser.add_argument(arg)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    report = read(E/'review'/(args.run+'.json'))
    count = {}
    max_d = 0.
    checked_cases = []
    missing = []
    for case in report['cases']:
        q, batch, tag = [case[k] for k in ('q','batch','tag')]
        grouping = tag.rsplit('_',1)[0] if batch=='icl' else 'hall'
        path = R17/args.fits/batch/grouping
        feat = R17/args.visuals/batch/grouping/'features.json'
        if not feat.exists() or not (path/'candidates.json').exists() or q not in cache_json(feat).get(tag,{}):
            if not args.partial:
                raise ValueError(('Missing requested data',batch,tag,q))
            missing.append([batch,tag,q])
            continue
        values = cache_json(feat)[tag][q]
        totals, delta = checked(cache_json(path/'candidates.json')[tag][q], get_fits(path/'pnp/support.jsonl.gz'),
                                values,case,batch,tag)
        max_d=max(delta,max_d)
        for key, n in totals.items():
            count[key] = count.get(key,0)+n
        checked_cases.append([batch,tag,q])
    assert checked_cases
    result = dict(inputs=[args.run,args.fits,args.visuals],checked_cases=checked_cases,missing=missing,
                  counts=count, max_score_difference=max_d)
    save(E/'review'/(args.run+'_'+args.visuals+'.json'), result)
    print(result['counts'],len(missing),'missing',flush=True)

if __name__ == '__main__':
    main()
