"""Review three 18-low models, both five-lists, actual depth/pose fits and their public archive."""
import gzip
import json
import numpy as np
from .common import EVIDENCE, OLD, R, errors, publish, read, rows, sha
from .selection import ICL, Q, SEL, verify_group
from .repeats import verify_sparse


def compute():
    op=R/'operations/low18_score_001'
    assert (op/'exit').read_text().strip()=='0'
    root=R/'icl/low18_001'
    build=R/'icl/build_quota18_001'
    groups=read(SEL/'groups_quota18.json')
    sites=read(SEL/'sites_quota18.json')
    truth=rows(ICL/'lists/dev_low.json')
    cameras=rows(ICL/'lists/gallery_low.json')
    archive=EVIDENCE/'bundles/low18_001.json.gz'
    with gzip.open(archive,'rt') as f:
        portable=json.load(f)
    assert portable['truth']==sha(ICL/'lists/dev_low.json') and portable['cameras']==sha(ICL/'lists/gallery_low.json')
    assert set(portable['series'])=={f'{g}_{k}' for g in groups for k in ('fixed','own')}
    fixed=read(OLD.parent/'icl/acquisition_001/dev/fixed.json')
    result={}
    sample={}
    for g in ('GQ18','MQ18','TQ18'):
        assert set(groups[g])==set(rows(build/'inputs'/g/'manifest.json'))
        assert len(sites[g])==18 and {k.split('_')[0] for k in groups[g] if k.endswith('h018')}==set(sites[g])
        result[g]=verify_group(g,build,truth,cameras,run='low18_001',budget=18)
        ranks=read(root/g/'rank/ranks.json')['ranking']
        local=build/'observe'/g/'gallery'
        raw=verify_sparse(root/g/'X',Q,local,cameras,None,ranks,fixed)
        result[g]['raw_replay']=raw
        source=read(root/g/'X/solve/pairs.json')
        bundle=portable['banks'][f'{g}/X/solve']['pairs']
        assert bundle==source
        requested={r['g'] for r in source}
        assert set(portable['local_inputs'][g]['rgb'])==set(portable['local_inputs'][g]['z'])==requested
        for gid in requested:
            for kind,ext in [('rgb','.png'),('z','.npy')]:
                assert portable['local_inputs'][g][kind][gid]==sha(local/kind/(gid+ext))
        for mode in ('own','fixed'):
            part=portable['series'][g+'_'+mode]
            assert not part['full'] and part['summary']['U'] is None
            assert part['winners']==read(root/g/mode/'winners.json')
        if g=='TQ18':
            chosen={mode:read(root/g/mode/'winners.json') for mode in ('own','fixed')}
            bank={(r['q'],r['g']):r for r in source}
            cases={q for q in truth if chosen['own'][q]['estimate_c2w'] is not None and
                   (lambda da: da[0]>1 or da[1]>60)(errors(chosen['own'][q]['estimate_c2w'],truth[q]['c2w']))}
            assert len(cases)==1
            q=cases.pop()
            sample={'q':q}
            for mode,five in [('own',ranks[q][:5]),('fixed',fixed[q])]:
                items=[]
                for rank,gid in enumerate(five,1):
                    cand=bank[q,gid]
                    d,a=(errors(cand['estimate_c2w'],truth[q]['c2w']) if cand['status']=='SOLVED' else (None,None))
                    items.append(dict(rank=rank,g=gid,status=cand['status'],inliers=cand.get('inliers'),
                                      depth=cand['depth'],median_px=cand.get('median_px'),error_m=d,error_deg=a,
                                      winner=chosen[mode][q]['g']==gid))
                sample[mode]=items
        print(g,result[g]['own']['C'],result[g]['own']['severe'],result[g]['fixed']['C'],raw['n'],flush=True)
    publish('low18',dict(results=result,severe_counterexample=sample,bundle=sha(archive)))


if __name__=='__main__':
    compute()
