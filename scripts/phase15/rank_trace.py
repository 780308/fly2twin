"""Describe already sealed cosine rankings and reference support. No new retrieval or solves."""
import argparse
import math
from pathlib import Path
from statistics import mean,median

import numpy as np
from PIL import Image

from scripts.phase12.runtime import read,sha,write
from .bench import ROOT
from .recount import geodata
from .tables import table


def rgb(path):
    with Image.open(path) as image:
        assert image.mode=='RGB'
        return np.asarray(image,dtype=np.float32)


def measure(world,arm,g):
    truth=np.load(world/'z'/(g+'.npy'))
    estimate=np.load(arm/'z'/(g+'.npy'))
    a=rgb(arm/'rgb'/(g+'.png'))
    w=rgb(world/'rgb'/(g+'.png'))
    ok=truth>0
    pred=estimate>0
    overlap=ok&pred
    used=overlap&(abs(truth-estimate)<=.05)
    missing=ok&~pred
    assert pred.any() and ok.any()
    def fraction(mask):
        return float(mask.sum()/ok.sum())
    def mae(mask):
        return float(np.abs(w[mask]-a[mask]).mean()) if mask.any() else None
    return dict(valid=int(ok.sum()),predicted=int(pred.sum()),q05=fraction(used),
        missing=fraction(missing),beyond6=fraction(truth>6),beyond10=fraction(truth>10),
        missing6=fraction(missing&(truth>6)),missing10=fraction(missing&(truth>10)),
        zero_rgb=float(np.mean(~a.any(2))),blank=bool(not a.any()),all_mae=mae(ok),retained_mae=mae(used),
        retained=int(used.sum()),valid_z_median_error=float(np.median(np.abs(truth[overlap]-estimate[overlap]))))


def describe(out):
    root=ROOT/'room'
    d=root/'formal_001/confirm'
    world=root/'prep_001/capture_001/gallery_low'
    truth,gate=geodata()
    queries,gallery=truth['room','confirm']
    order=sorted(queries)
    cache={}
    for arm in ('M90','M36','H','W'):
        p=d/'rank'/arm
        meta=read(p/'ranks.json')
        assert sha(p/'rank/result')==meta['sha'] and meta['empty']==[]
        with (p/'rank/result').open('rb') as f:
            ranks,scores,test=(np.load(f,allow_pickle=False) for _ in range(3))
        assert test.tolist()==[96,96]
        for i,n in enumerate(meta['opaque_q']):
            query=order[n]
            images=[sorted(gallery)[meta['opaque_g'][j]] for j in ranks[i]]
            assert images==meta['ranking'][query]
            cache[query,arm]=dict(zip(images,map(float,scores[i])))
    pairs,details,summaries=[],[],{}
    for arm in ('M90','M36','H'):
        library=root/'build_001/observe'/arm/'gallery'
        metrics={g:measure(world,library,g) for g in sorted(gallery)}
        for g,v in metrics.items():
            details.append(dict(scene='room',run='build_001',arm=arm,g=g,**v))
        selected=[]
        for q in order:
            count=gate['room','confirm',q]
            a=cache[q,arm]
            w=cache[q,'W']
            first=next(iter(a))
            best=next(g for g in a if count[g][2])
            near=next(g for g in w if count[g][2])
            direct=next(iter(w))
            def index(v,g):
                return list(v).index(g)+1
            def keep(prefix,g):
                return {prefix+'_'+k:metrics[g][k] for k in ('missing','beyond6','beyond10','q05','retained_mae')}
            record=dict(scene='room',run='formal_001',arm=arm,id=q,segment=queries[q]['segment'],
                top=first,top_sim=a[first],top_d_m=count[first][0],top_r_deg=count[first][1],
                first_eligible=best,eligible_rank=index(a,best),eligible_sim=a[best],gap=a[first]-a[best],
                w_top=direct,w_top_rank_in_a=index(a,direct),w_first_eligible=near,w_eligible_rank=index(w,near),
                same_id_w_rank=index(w,best),same_id_w_sim=w[best],a_top_w_rank=index(w,first),
                shared_top5=len(set(list(a)[:5])&set(list(w)[:5])),
                **keep('top',first),**keep('eligible',best),**keep('w_top',direct))
            selected.append(record)
            pairs.append(record)
        summaries[arm]=dict(self_reidentification=[96,96],unique_first=len(set(s['top'] for s in selected)),
            top5_shared_queries=sum(s['shared_top5']>0 for s in selected),
            eligible_more_missing=sum(s['top_missing']<s['eligible_missing'] for s in selected))
        for key in ('top_missing','eligible_missing','w_top_missing','top_beyond6','eligible_beyond6',
                    'top_beyond10','eligible_beyond10','eligible_rank','w_eligible_rank','same_id_w_rank',
                    'w_top_rank_in_a','a_top_w_rank','gap','top_sim','eligible_sim','same_id_w_sim',
                    'top_retained_mae','eligible_retained_mae'):
            a=[s[key] for s in selected]
            summaries[arm][key]=dict(min=min(a),median=median(a),mean=mean(a),max=max(a))
        print(arm,{k:round(summaries[arm][k]['median'],4) for k in
              ('top_missing','eligible_missing','eligible_rank','w_eligible_rank','w_top_rank_in_a','gap')})
    table(out/'room_gallery.csv',details)
    table(out/'room_rank_pairs.csv',pairs)
    write(out/'room_rank_summary.json',summaries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    describe(p.parse_args().out)
