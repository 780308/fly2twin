"""Cross-matcher common support and 10 m truncation on independently recovered fixed estimates."""
import argparse
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from .commons import read, save
from .source import E, R17
from .visual import decide, describe, field
from .render import Renderer


@lru_cache(maxsize=6)
def data(path):
    return read(path)


def recheck(origin, name):
    cases=read(E/'review'/(origin+'.json'))['cases']
    directory=R17/'review'/origin
    mapped={Path(x['packet']).stem:x for x in read(directory/'mapping.json')}
    groups={}
    for c in cases:
        groups.setdefault(mapped[c['case']]['scene'],[]).append(c)
    result=[]
    for scene, pack in groups.items():
        renderer=Renderer(scene,directory/'intersect.so')
        records={}
        for c in pack:
            item=mapped[c['case']]
            if 'production' in item:
                dst=R17/'deploy'/item['production']
                features=data(dst/'visual/features.json')[c['tag']][c['q']]
                plans=data(dst/'decisions.json')[c['tag']][c['q']]['plans']
            else:
                group=c['tag'].rsplit('_',1)[0] if c['batch']=='icl' else 'hall'
                features=data(R17/'visual_001'/c['batch']/group/'features.json')[c['tag']][c['q']]
                plans=data(R17/'old_blind_001'/(c['batch']+'.json'))['decisions'][c['tag']][c['q']]['plans']
            q = cv2.imread(item['rgb'])[:,:,::-1]
            query,texture=describe(q)
            rows=[r for r in c['fit'] if r['status']=='SOLVED']
            capped=[]
            far=[]
            all_fields={}
            with np.load(directory/'fit/products'/item['packet'],allow_pickle=False) as d:
                for r in rows:
                    rank=r['rank']
                    uv={k:d[str(rank)+'_'+k] for k in ('valid','initial','final')}
                    rgb,z,_=renderer.render(r['estimate_c2w'])
                    full=field(query,texture,rgb,z,uv)
                    all_fields[rank]=full
                    f=z>10.
                    if f.any():
                        rgb[f]=0
                        z[f]=0
                        capped.append(field(query,texture,rgb,z,uv))
                    else:
                        capped.append(full)
                    far.append(int(f.sum()))
            decision=decide(rows,capped)
            summary=dict(q=c['q'],tag=c['tag'],batch=c['batch'], far_pixels=far,
                         rank=decision['scores']['V-held']['rank'] if rows else 0)
            assert summary['rank']==plans['10m/A']['rank']
            errors=[]
            if rows:
                for score, official in zip(decision['scores']['V-held']['candidates'],
                                            features['A'][1]['scores']['V-held'],strict=True):
                    assert (score['windows'],score['mask'])==(official['n'],official['mask'])
                    if score['d'] is not None:
                        err=abs(score['d']-official['d']); assert err<1e-12
                        errors.append(err)
                    else:
                        assert official['d'] is None
            summary['max_score_error']=max(errors,default=0)
            result.append(summary)
            records[c['batch'],c['q'],c['tag']]=(c,features,plans,all_fields,summary)
        for (batch,q,tag), (x,f,p,fields,summary) in records.items():
            other=records.get((batch,q,tag[:-1]+'SIFT')) if tag.endswith('_X') else None
            if not other:
                continue
            s,_,_,sift_fields,_=other
            rank=x['A']['B0']
            if rank and rank in sift_fields:
                xrow=x['fit'][rank-1]; srow=s['fit'][rank-1]
                compared=decide([dict(xrow,rank=1),dict(srow,rank=2)],[fields[rank],sift_fields[rank]])
                scores=compared['scores']['V-held']['candidates']
                for ind,main in zip(scores,f['C'][0]['scores']['V-held'],strict=True):
                    assert ind['windows']==main['n'] and ind['mask']==main['mask']
                    assert (ind['d'] is None and main['d'] is None) or abs(ind['d']-main['d'])<1e-12
                swap=scores[0]['d'] is not None and scores[1]['d'] < scores[0]['d']
                tool='SIFT' if swap else 'X'
                summary['dual']=dict(scores=[r['d'] for r in scores],tool=tool,rank=rank,available=True)
            else:
                tool='X'
                summary['dual']=dict(tool=tool,rank=rank,available=False)
            assert p['C/compare']['tool']==tool and p['C/compare']['rank']==rank
    save(E/'review'/(name+'.json'),result)
    print(len(result),sum('dual' in r for r in result),sum('dual' in r and r['dual']['available'] for r in result))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('origin')
    parser.add_argument('name')
    args=parser.parse_args()
    cv2.setNumThreads(4)
    recheck(args.origin,args.name)
