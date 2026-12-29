"""Standalone post-seal measurement. Never imported by a matching or pose worker."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse

import numpy as np

from scripts.phase12.runtime import read,sha,write
from .geometry import validate,visibility,pose_error
from .intake import K
from .bench import stage


def outcome(estimate,truth):
    if estimate is None:
        return dict(state='NO_POSE',t=None,r=None,strict=False,severe=False)
    t,r=pose_error(np.array(estimate),truth)
    return dict(state='CORRECT' if t<=.5 and r<=30 else 'WRONG',t=t,r=r,
                strict=t<=.05 and r<=5,severe=t>1 or r>60)


def poses(path):
    doc=read(path)
    assert doc['K']==K
    result={f['id']:np.array(f['c2w'],float) for f in doc['frames']}
    assert len(result)==len(doc['frames'])
    for r in result.values():
        np.testing.assert_allclose(r[:3,:3].T@r[:3,:3],np.eye(3),atol=1.e-6)
        assert abs(np.linalg.det(r[:3,:3])-1)<1.e-6
    return result


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['segment']].append(r)
    counts=Counter(r['state'] for r in rows)
    assert len(rows)==40==sum(counts.values()) and len(groups)==4 and all(len(g)==10 for g in groups.values())
    def hits(rr):
        return sum(r['state']=='CORRECT' for r in rr)
    return dict(n=len(rows),correct=hits(rows),wrong=counts['WRONG'],none=counts['NO_POSE'],
                failures=counts['FAILED'],strict=sum(r['strict'] for r in rows),severe=sum(r['severe'] for r in rows),
                segments={s:hits(groups[s]) for s in sorted(groups)},
                top1=sum(r['top1'] for r in rows),top5=sum(r['top5'] for r in rows),
                sufficient=sum(r['enough'] for r in rows),
                statuses=dict(Counter(a['status'] for r in rows for a in r['attempts'])))


def verify_receipt(root,folder):
    rec=read(root/'receipts'/folder.relative_to(root).with_suffix('.json'))
    if rec['status']!='complete' or any(sha(folder/k)!=v for k,v in rec['files'].items()):
        raise ValueError(f'Incomplete or changed stage {folder}')


def judge(job,meta,root,out):
    # Check both seals before loading any query label.
    sol,match=Path(job['solution']),Path(job['match'])
    verify_receipt(root,match)
    verify_receipt(root,sol)
    seal=read(sol/'seal.json')
    assert sha(sol/'pnp/result')==seal['output'] and sha(match/'index.json')==seal['matches']
    idx=read(match/'index.json')
    assert sha(match/'matches.npz')==idx['matches_sha']
    with np.load(match/'matches.npz',allow_pickle=False) as src:
        points,counts,slots,grid=(src[k] for k in ('points','counts','slots','grid'))
    assert counts.shape==slots.shape==(40,5) and counts.sum()==len(points)
    assert slots.tolist()==idx['slots']
    modes=read(sol/'pnp/result')
    lists=Path(meta['lists'])
    qp=lists/(meta['split']+'_low.json')
    gp=lists/'gallery_low.json'
    assert sha(gp)==seal['gallery']
    gt=poses(qp)
    table={f['id']:f['segment'] for f in read(qp)['frames']}
    gg=poses(gp)
    assert len(gg)==96 and len(gt)==40 and set(gt)==set(idx['q'])
    if job['order']=='fixed':
        rank=read(root/'fixed.json')
    else:
        rank=read(root/'rank'/job['order']/'ranks.json')['ranking']
    k=np.array(K)
    zbank={}
    def z(path,name):
        return np.load(Path(path)/'z'/(name+'.npy'),allow_pickle=False)
    bases=[]
    cuts=np.r_[0,counts.cumsum()]
    checks={'valid':[],'reason':[],'error':[]}
    y,x=np.mgrid[4:480:8,4:640:8]
    samples=np.column_stack((x.ravel(),y.ravel()))
    for i,q in enumerate(idx['q']):
        qz=z(meta['query'],q)
        gate={g:pose_error(v,gt[q]) for g,v in gg.items()}
        eligible=[g for g,(t,r) in gate.items() if t<=.5 and r<=30]
        five=[idx['g'][j] for j in slots[i]]
        assert rank[q][:5]==five and len(set(five))==5
        attempts=[]
        for j,g in enumerate(five):
            pos=i*5+j
            at=slice(cuts[pos],cuts[pos+1])
            p=points[at]
            assert idx['hashes'][pos]==sha256(p.astype('<f8').tobytes()).hexdigest()
            if g not in zbank:
                zbank[g]=z(meta['world'],g)
            gz=zbank[g]
            stats,hits,reason,errors=validate(p,gt[q],gg[g],qz,gz,k)
            checks['valid'].append(hits)
            checks['reason'].append(reason)
            checks['error'].append(errors.astype('f4'))
            _,view=visibility(samples,gt[q],gg[g],qz,gz,k)
            t,r=gate[g]
            a=dict(g=g,dist=t,deg=r,eligible=g in eligible,co_visible=int((view==0).sum()),
                   samples=len(view),native=idx['native'][pos],match_sha=idx['hashes'][pos],
                   seconds_match=idx['seconds'][pos],**stats)
            if 'grid' in modes:
                a['grid']=validate(p[grid[at]],gt[q],gg[g],qz,gz,k)[0]
            attempts.append(a)
        top=attempts[0]
        base=dict(id=q,segment=table[q],eligible=len(eligible),top1=top['eligible'],top5=any(a['eligible'] for a in attempts),
                  rank1_failure=('PASS' if top['eligible'] else 'NO_ELIGIBLE' if not eligible else
                                 'ORIENTATION' if top['dist']<=.5 else 'DISTANT' if top['deg']<=30 else 'DISTANT_AND_TURN'))
        bases.append((base,attempts))
    np.savez_compressed(out/'correspondence.npz',**{k:np.concatenate(v) for k,v in checks.items()})
    summaries={}
    for mode,results in modes.items():
        rows=[]
        for (base,stats),trial in zip(bases,results,strict=True):
            q=base['id']
            attempts=[]
            for a,b in zip(trial['attempts'],stats,strict=True):
                extra=b['grid'] if mode=='grid' else {}
                b={k:v for k,v in b.items() if k!='grid'}
                data={**a,**b,**extra,**outcome(a.get('estimate_c2w'),gt[q])}
                assert a['matches']==data['judged']+sum(data[k] for k in ('border','missing','edge','outside','occluded','conflict'))
                attempts.append(data)
            j=trial['chosen']
            estimate=attempts[j-1]['estimate_c2w'] if j else None
            rows.append(dict(**base,**outcome(estimate,gt[q]),rank=j,selected=attempts[j-1]['g'] if j else None,
                             estimate=estimate,seconds_solve=trial['seconds'],attempts=attempts,
                             enough=any(a['correct']>=12 and a['q_cells']>=4 for a in attempts)))
        rows.sort(key=lambda r:r['id'])
        write(out/(mode+'.json'),rows)
        summaries[mode]=summarize(rows)
    write(out/'summary.json',summaries)
    print(job['label'],summaries['native'],flush=True)


def run(manifest,verify):
    root=manifest.parent
    meta=read(manifest)
    # Separate score folders ensure the native historical replay is not overwritten.
    for j in meta['jobs']:
        sol,match=Path(j['solution']),Path(j['match'])
        target='scored/'+meta['phase']+'/'+j['label']
        inputs=[manifest,sol/'seal.json',sol/'pnp/result',match/'index.json',match/'matches.npz',
                Path(meta['lists'])/(meta['split']+'_low.json'),Path(meta['lists'])/'gallery_low.json',
                Path(meta['query'])/'z',Path(meta['world'])/'z',
                root/'fixed.json' if j['order']=='fixed' else root/'rank'/j['order']/'ranks.json']
        stage(root,target,inputs,['judge.py','geometry.py'],lambda out:judge(j,meta,root,out),verify)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    run(a.manifest,a.verify)
