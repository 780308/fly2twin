"""Apply the committed development-only nomination order once, using no holdout data."""
from statistics import mean
from pathlib import Path
from scripts.phase12.runtime import read,write,sha
from .freeze import R,LOCK
from .series import inspect_series
from .ledger import verify
from .room_rank import VARIANTS

BASE='AlexNet_V00_A_X'
MAIN='AlexNet_V11_A_X'


def timings(d):
    rank=read(Path(d['rank'])/'ranks.json')
    winners=read(Path(d['choice'])/'winners.json')
    bank={(r['q'],r['g']):r for p in d['solved'] for r in read(Path(p)/'pairs.json')}
    rows={}
    for q,r in rank['ranking'].items():
        s=rank['query_s'][q]
        five=[bank[q,g] for g in r[:5]]
        rows[q]=dict(extract_s=s['extract_s'],rank_s=s['matrix_s']+s['sort_s'],
                     match_s=sum(a['match_s']+a['filter_s'] for a in five),
                     pose_s=sum(a['pnp_s'] for a in five)+winners[q]['choice_s'])
    return rows


def main():
    root=R/'room/dev_001'
    scores={}
    for desc in ('AlexNet','NetVLAD'):
        for v in VARIANTS:
            if v=='W':
                continue
            tag=f'{desc}_{v}_A_X'
            series=root/'series'/(tag+'.json')
            d=inspect_series(series)
            assert d['full'] and d['split']=='dev' and d['asset']=='A' and d['tool']=='X'
            folder=root/'scored'/tag
            assert verify(folder)['parents']['params']['series']==sha(series)
            row=read(folder/'summary.json')
            assert row['N']==40 and not row['failed']
            scores[tag]=dict(**row,mean_online_s=mean(sum(t.values()) for t in timings(d).values()),
                             series_sha=sha(series),summary_sha=sha(folder/'summary.json'))
    b=scores[BASE]
    for r in scores.values():
        r['eligible']=(r['C']>b['C'] and r['wrong']<=b['wrong'] and
                       set(r['severe_ids'])<=set(b['severe_ids']))
    order=sorted((k for k,r in scores.items() if r['eligible']),
                 key=lambda k:(-scores[k]['C'],-scores[k]['strict'],scores[k]['mean_online_s'],k))
    extra=order[0] if order and order[0]!=MAIN else None
    selection=dict(candidates=scores,priority=order,primary=MAIN,extra=extra,reference=BASE,
                   cost_basis='measured batch query extraction + sort + five cached pair times; cold validation separate',
                   dominant=max(zip(b['losses'][:3],(1,2,0),('N-U','U-R','R-C')))[2],
                   development_sha=sha(LOCK/'development.json'))
    dest=LOCK/'nomination.json'
    if dest.exists():
        assert selection==read(dest)
    else:
        write(dest,selection)
    for name,r in scores.items():
        print(name,r['C'],r['strict'],r['wrong'],r['eligible'],round(1000*r['mean_online_s'],2))
    print('primary',MAIN,'extra',extra,'dominant',selection['dominant'])


if __name__=='__main__':
    main()
