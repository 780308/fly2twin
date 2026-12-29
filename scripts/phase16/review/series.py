"""Independent ranking, restricted winner, attribution and nomination checks from raw stage outputs."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean
import numpy as np

from .common import A, EVIDENCE, LIST, Q, R, REPO, W, WORK, correct, errors, fingerprint, publish, read, rgb, rows, sha
from .cross import winner
from .permissions import anonymous

ICL=WORK/'phase14_robot_view/icl/main_001'


def ranking(path,query,library,ids,gs):
    meta=read(path/'ranks.json')
    run=read(path.parent/(path.name+'.receipt.json'))['parents']['params']
    assert run['q']=={k:sha(query/'rgb'/(k+'.png')) for k in ids}
    assert run['g']=={k:sha(library/'rgb'/(k+'.png')) for k in gs}
    rng=np.random.default_rng(918286)
    qi=rng.permutation(len(ids))
    gi=rng.permutation([gs.index(k) for k in meta['active']])
    assert qi.tolist()==meta['opaque_q'] and gi.tolist()==meta['opaque_g']
    assert sorted(meta['active']+meta['empty']) == gs and not (set(meta['active']) & set(meta['empty']))
    anonymous(path/'features',(np.stack([rgb(query,ids[i]) for i in qi]),
                               np.stack([rgb(library,gs[i]) for i in gi])))
    with (path/'features/result').open('rb') as f:
        raw,qf,gf,timing,query_time=[np.load(f,allow_pickle=False) for _ in range(5)]
        if meta['descriptor']=='AlexNet':
            ctrl=np.load(f,allow_pickle=False)
            assert ctrl.tolist()==[len(gi),len(gi)]
        assert not f.read(1)
    assert np.isfinite(raw).all()
    assert np.allclose(np.linalg.norm(qf,axis=1),1,atol=2e-6)
    assert np.allclose(np.linalg.norm(gf,axis=1),1,atol=2e-6)
    # Different BLAS implementations can round the last float32 bits differently.
    double=qf.astype('f8')@gf.astype('f8').T
    max_err=float(np.max(np.abs(double-raw)))
    assert max_err<5e-6
    for row,i in enumerate(qi):
        order=np.argsort(-raw[row],kind='stable')
        assert meta['ranking'][ids[i]]==[gs[gi[j]] for j in order]
        assert np.array_equal(meta['scores'][ids[i]],raw[row,order])
    return max_err


@lru_cache(maxsize=24)
def records(path):
    return read(path/'pairs.json')


def evaluate(doc,truth,cameras,check_scored=True):
    rank=Path(doc['rank'])
    rankmeta=read(rank/'ranks.json') if rank.is_dir() else {'ranking':read(rank)}
    entries=rankmeta['ranking']
    out=Path(doc['choice'])
    winners=read(out/'winners.json')
    seal=read(out/'seal.json')
    rw=seal['cmd']
    assert '--unshare-all' in rw and '--clearenv' in rw and seal['exit']==0
    ro={rw[i+2]:rw[i+1] for i,token in enumerate(rw) if token=='--ro-bind'}
    assert ro=={'/usr':'/usr','/decision.py':str(REPO/'scripts/phase16/choose.py')}
    assert sha(out/'opens')==seal['opens'] and sha(out/'winners.json')==seal['output']
    assert set(truth)==set(winners)==set(entries)
    bank={}
    for p in map(Path,doc['solved']):
        for a in records(p):
            pair=a['q'],a['g']
            assert pair not in bank and a['local_rgb']==doc['asset']==a['depth_id'] and a['tool']==doc['tool']
            bank[pair]=a
    full=doc['full']
    assert not full or set(bank)=={(q,g) for q in truth for g in cameras}
    counts=Counter()
    segments=Counter()
    states={}
    request=[]
    times=[]
    severe_ids=[]
    for q in sorted(truth):
        p=truth[q]['c2w']
        order=entries[q]
        assert len(order)>=5 and len(order)==len(set(order))
        fits=[bank[q,g] for g in order[:5]]
        request.append([[a['status']=='SOLVED',a.get('inliers'),a.get('median_px')] for a in fits])
        pos,win=winner(fits)
        w=winners[q]
        assert (w['chosen'],w['g'],w['estimate_c2w'])==(pos,win['g'] if win else None,win['estimate_c2w'] if win else None)
        if rank.is_dir():
            rt=rankmeta['query_s'][q]
            times.append(sum(rt.values())+sum(x['match_s']+x['filter_s']+x['pnp_s'] for x in fits)+w['choice_s'])
        ret={g for g in (order if full else order[:5]) if correct(bank[q,g],p)}
        geo={g for g in cameras if correct({'status':'SOLVED','estimate_c2w':cameras[g]['c2w']},p)}
        u=bool(ret) if full else None
        r=bool(ret & set(order[:5]))
        if win:
            d,ang=errors(win['estimate_c2w'],p)
            state='CORRECT' if d<=.5 and ang<=30 else 'WRONG'
            strict=bool(d<=.05 and ang<=5)
            severe=bool(d>1 or ang>60)
        else:
            state='NO_POSE'
            strict=severe=False
        if severe:
            severe_ids.append(q)
        if state=='CORRECT':
            segments[truth[q]['segment']]+=1
        counts.update({state:1,'U':int(bool(u)),'R':int(r),'strict':int(strict),'severe':int(severe)})
        first=lambda keys: next((i for i,g in enumerate(order,1) if g in keys),None)
        states[q]=dict(state=state,strict=strict,severe=severe,U=u,R=r,C=state=='CORRECT',
                       first_geo=first(geo),first_correct=first(ret),geometric5=bool(geo & set(order[:5])),
                       loss='C' if state=='CORRECT' else 'R-C' if r else ('U-R' if u else 'N-U') if full else None)
    assert fingerprint(request)==seal['input']
    summary=dict(N=len(truth),U=counts['U'] if full else None,R=counts['R'],C=counts['CORRECT'],
                 wrong=counts['WRONG'],no_pose=counts['NO_POSE'],strict=counts['strict'],severe=counts['severe'],
                 failed=0,severe_ids=severe_ids)
    if check_scored:
        score=R/doc['scene']/doc['run']/'scored'/doc['tag']
        original=read(score/'summary.json')
        assert all(original[k]==v for k,v in summary.items()),doc['tag']
        for row in read(score/'queries.json'):
            for k,v in states[row['q']].items():
                assert row[k]==v,(doc['tag'],row['q'],k,row[k],v)
    return summary|dict(segment_correct=dict(sorted(segments.items())),mean_online_s=mean(times) if times else None)


def nomination(report):
    frozen=read(EVIDENCE/'locks/nomination.json')
    candidates=frozen['candidates']
    assert len(candidates)==8
    base=report['AlexNet_V00_A_X']
    eligible=[]
    for tag,s in candidates.items():
        ours=report[tag]
        for key in ('C','U','R','wrong','no_pose','strict','severe_ids'):
            assert ours[key]==s[key]
        assert abs(ours['mean_online_s']-s['mean_online_s'])<1e-10
        guard=ours['C']>base['C'] and ours['wrong']<=base['wrong'] and set(ours['severe_ids'])<=set(base['severe_ids'])
        assert guard==s['eligible']
        if guard:
            eligible.append(tag)
    eligible.sort(key=lambda k:(-report[k]['C'],-report[k]['strict'],report[k]['mean_online_s'],k))
    assert eligible==frozen['priority'] and frozen['extra']==eligible[0] and frozen['primary']=='AlexNet_V11_A_X'
    return frozen['extra']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',default='dev_001')
    ap.add_argument('--split',choices=['dev','confirm'],default='dev')
    args=ap.parse_args()
    root=R/'room'/args.run
    if args.split=='confirm':
        from .confirmation import authorized_scored
        query,_=authorized_scored(args.run)
        truth=rows(R/'room/geometry_holdout_001/poses.json')
    else:
        query=Q
        truth=rows(LIST/'confirm_low.json')
    cams=rows(LIST/'gallery_low.json')
    rank_checks={}
    for tool in ('AlexNet','NetVLAD'):
        for variant in ('V00','V01','V10','V11','W'):
            path=root/'rank'/tool/variant
            library=W if variant=='W' else R/'room/gallery_001'/variant
            rank_checks[tool+'_'+variant]=ranking(path,query,library,sorted(truth),sorted(cams))
    report={}
    for p in sorted((root/'series').glob('*.json')):
        doc=read(p)
        assert doc['split']==args.split
        report[p.stem]=evaluate(doc,truth,cams)
    names={f'{d}_{v}_A_{t}' for d in ('AlexNet','NetVLAD') for v in ('V00','V01','V10','V11','W') for t in ('X','SIFT')}
    names.update(f'{d}_W_W_{t}' for d in ('AlexNet','NetVLAD') for t in ('X','SIFT'))
    if args.split=='dev':
        names.update(f'AlexNet_V00_W_{t}' for t in ('X','SIFT'))
    assert set(report)==names, set(report)^names
    result=dict(comparisons=report,max_abs_cosine_error=rank_checks)
    if args.split=='dev':
        result['extra_nomination']=nomination(report)
    publish(args.run+'_series',result)


if __name__=='__main__':
    main()
