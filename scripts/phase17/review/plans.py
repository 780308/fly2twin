"""Bind the independent ranking and refusal to the declared packet and sealed output."""
import argparse
from collections import Counter
from pathlib import Path
from .commons import read, save, sha
from .source import E, R17


def verify(case, plans, tau):
    a, b = case['A'], case['B']
    best = a['B0']
    assert plans['B0']['rank'] == plans['B0']['original'] == best
    solved = [r for r in case['fit'] if r['status']=='SOLVED']
    def valid(plan, rank, rejected):
        assert plan['rank'] == rank and plan['rejected'] is rejected
        assert plan['original'] == best
    for method in ('V-base','V-common','V-held','V-random','V-all'):
        plan = plans[method]
        if not solved:
            assert plan['reason']=='NO_POSE'
            valid(plan,0,False)
        else:
            actual = a['scores'][method]
            valid(plan,actual['rank'],False)
            assert plan['verified'] is actual['evidence']
            assert plan['reason'] == ('VERIFIED' if actual['evidence'] else 'INSUFFICIENT_EVIDENCE')
        for scope in ('B/','all/'):
            p = plans[scope+method]
            assert p['tau']==tau[method]
            if not solved:
                reason, drop = 'NO_POSE', False
            elif scope=='B/' and len(solved)!=1:
                reason, drop = 'NOT_TRIGGERED', False
            else:
                entry, = b['scores'][method]['candidates']
                assert entry['rank']==best
                distance = entry['d']
                if distance is None:
                    reason, drop = 'INSUFFICIENT_EVIDENCE', False
                elif tau[method] is None:
                    reason, drop = 'UNCALIBRATED', False
                else:
                    assert abs(p['d']-distance) < 1e-12
                    # The frozen threshold and primary recorded distance decide
                    # exact equality. The independent float64 sum order may vary by one ULP.
                    if abs(distance-tau[method]) <= 1e-12:
                        distance = p['d']
                    drop = distance > tau[method]
                    reason = 'ABOVE_THRESHOLD' if drop else 'VERIFIED'
            valid(p, 0 if drop else best, drop)
            assert p['reason']==reason
    return plans['B/V-held']['reason']


def audit_old(name):
    rows=read(E/'review'/(name+'.json'))['cases']
    root=R17/'old_blind_001'
    seal=read(root/'seal.json')
    assert seal['tau']==sha(E/'tau.json')
    files={p.stem:read(p)['decisions'] for p in sorted(root.glob('*.json')) if p.name in seal['files']}
    for path,digest in seal['files'].items():
        assert sha(root/path)==digest
    counts=Counter()
    tau=read(E/'tau.json')['tau']
    for row in rows:
        policy=files[row['batch']][row['tag']][row['q']]['plans']
        counts[verify(row,policy,tau)] += 1
    output=dict(cases=len(rows),B_held_status=dict(counts),comparisons_per_case=16,
                bound_blind_seal=sha(root/'seal.json'))
    save(E/'review'/(name+'_decisions.json'),output)
    print(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    args=parser.parse_args()
    audit_old(args.name)
