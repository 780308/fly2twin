"""Post-seal scoring. Deliberately has no callable path from an inference worker."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from scripts.phase12.runtime import read,write,sha
from scripts.phase15.geometry import pose_error
from .freeze import L,R,H
from .ledger import code,stage
from .series import inspect_series
from .pairs import load_candidates

KS=(1,5,10,20,96)


def annotation(scene,split):
    if scene=='icl':
        return H/'lists'/(split+'_low.json'),H/'lists/gallery_low.json'
    if scene!='room' or split not in ('dev','confirm'):
        raise ValueError('Unknown split')
    return (L/'confirm_low.json' if split=='dev' else R/'room/geometry_holdout_001/poses.json'),L/'gallery_low.json'


def label(pose,truth):
    if pose is None:
        return dict(state='NO_POSE',t=None,r=None,strict=False,severe=False)
    t,a=pose_error(np.asarray(pose),truth)
    return dict(state='CORRECT' if t<=.5 and a<=30 else 'WRONG',t=t,r=a,strict=t<=.05 and a<=5,
                severe=t>1 or a>60)


def first(keys,valid):
    return next((i for i,g in enumerate(keys,1) if g in valid),None)


def summarize(rows):
    n=len(rows)
    full=all(r['U'] is not None for r in rows)
    u=sum(r['U'] for r in rows) if full else None
    recalled=sum(r['R'] for r in rows)
    counts=Counter(r['state'] for r in rows)
    c=counts['CORRECT']
    assert c+counts['WRONG']+counts['NO_POSE']==n
    assert c<=recalled and (not full or recalled<=u<=n)
    return dict(N=n,U=u,R=recalled,C=c,wrong=counts['WRONG'],no_pose=counts['NO_POSE'],failed=0,
                severe=sum(r['severe'] for r in rows),strict=sum(r['strict'] for r in rows),
                losses=[n-u,u-recalled,recalled-c,c] if full else None,
                geometric1=sum(r['geometric1'] for r in rows),geometric5=sum(r['geometric5'] for r in rows),
                recall={str(k):sum(bool(r['first_correct'] and r['first_correct']<=k) for r in rows)
                        for k in KS if k<=5 or full},
                wrong_ids=[r['q'] for r in rows if r['state']=='WRONG'],
                severe_ids=[r['q'] for r in rows if r['severe']])


def score(doc,qpath,gpath,folder):
    qs={f['id']:f for f in read(qpath)['frames']}
    gs={f['id']:np.asarray(f['c2w']) for f in read(gpath)['frames']}
    bank=load_candidates([Path(p) for p in doc['solved']],set(qs),set(gs),doc['full'])
    rank=Path(doc['rank'])
    ranks=read(rank/'ranks.json')['ranking'] if rank.is_dir() else read(rank)
    winners=read(Path(doc['choice'])/'winners.json')
    if len(qs)!=40 or len(gs)!=96 or set(qs)!=set(ranks) or set(qs)!=set(winners):
        raise ValueError('Incomplete roster')
    rows=[]
    attempts=[]
    for q in sorted(qs):
        truth=np.asarray(qs[q]['c2w'])
        order=ranks[q]
        if len(set(order))!=len(order) or len(order)<5 or (doc['full'] and set(order)!=set(gs)):
            raise ValueError('Rank multiplicity')
        eligible={g for g,p in gs.items() if label(p,truth)['state']=='CORRECT'}
        good=set()
        strict=set()
        for i,g in enumerate(order if doc['full'] else order[:5],1):
            cand=bank[q,g]
            result=label(cand.get('estimate_c2w'),truth)
            attempts.append(dict(q=q,g=g,rank=i,geometric=g in eligible,**result))
            if result['state']=='CORRECT':
                good.add(g)
            if result['strict']:
                strict.add(g)
        w=winners[q]
        top5=[bank[q,g] for g in order[:5]]
        expected=min([(v['inliers']*-1,v['median_px'],k) for k,v in enumerate(top5,1)
                      if v['status']=='SOLVED'],default=(0,0,0))[-1]
        assert w['chosen']==expected
        assert w['g']==(order[expected-1] if expected else None)
        assert w['estimate_c2w']==(top5[expected-1]['estimate_c2w'] if expected else None)
        prediction=label(w['estimate_c2w'],truth)
        u=bool(good) if doc['full'] else None
        r=bool(good.intersection(order[:5]))
        c=prediction['state']=='CORRECT'
        assert not c or r
        loss='C' if c else 'R-C' if r else ('U-R' if u else 'N-U') if doc['full'] else None
        rows.append(dict(q=q,segment=qs[q]['segment'],**w,**prediction,U=u,R=r,C=c,loss=loss,
                         U_strict=bool(strict) if doc['full'] else None,R_strict=bool(strict.intersection(order[:5])),
                         first_geo=first(order,eligible),first_correct=first(order,good),geo_n=len(eligible),
                         geometric1=order[0] in eligible,geometric5=bool(eligible.intersection(order[:5])),
                         good_n=len(good) if doc['full'] else None,good5=len(good.intersection(order[:5])),
                         first_correct_id=next((g for g in order if g in good),None),
                         first_geo_id=next((g for g in order if g in eligible),None)))
    assert sorted(Counter(r['segment'] for r in rows).values())==[10]*4
    write(folder/'queries.json',rows)
    write(folder/'attempts.json',attempts)
    write(folder/'summary.json',summarize(rows))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--scene',choices=('room','icl'),required=True)
    ap.add_argument('--run',required=True)
    ap.add_argument('--tags',nargs='+')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root=R/args.scene/args.run
    paths=sorted((root/'series').glob('*.json'))
    if not paths:
        raise ValueError('No sealed series')
    docs={p.stem:inspect_series(p) for p in paths}
    if any(doc['scene']=='room' and doc['split']=='confirm' for doc in docs.values()):
        from .authorize import complete
        complete(root,docs)
        if args.tags:
            raise ValueError('No selective confirmation scoring')
    for tag in args.tags or sorted(docs):
        d=docs[tag]
        q,g=annotation(d['scene'],d['split'])
        params=dict(series=sha(root/'series'/(tag+'.json')),truth=sha(q),gallery=sha(g),
                    code=code(['phase16/score.py','phase16/pairs.py','phase16/series.py','phase15/geometry.py']))
        path=stage(root/'scored'/tag,params,lambda p:score(d,q,g,p),args.verify)
        s=read(path/'summary.json')
        print(tag,*[s[k] for k in ('N','U','R','C','wrong','no_pose','strict','severe','geometric5')],flush=True)


if __name__=='__main__':
    main()
