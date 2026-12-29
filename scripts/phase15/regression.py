"""Read the five unsealed attempts and compare with all historical columns."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.phase12.runtime import read,sha,write
from .geometry import pose_error
from .intake import old,REF


def recount(root):
    out={}
    for split in ('confirm','dev'):
        truth={r['id']:np.array(r['c2w']) for r in read(REF/'lists'/f'{split}_low.json')['frames']}
        for arm in ('H','M90'):
            tag=arm+'_SIFT'
            d=root/split
            seal=read(d/'solve'/tag/'seal.json')
            assert seal['output']==sha(d/'solve'/tag/'pnp/result') and seal['matches']==sha(d/'match'/tag/'index.json')
            ranks=read(d/'rank'/arm/'ranks.json')['ranking']
            idx=read(d/'match'/tag/'index.json')
            runs=read(d/'solve'/tag/'pnp/result')['native']
            assert {r['id']:r['ranking'].split() for r in old('ranks',split,'A_'+arm)}==ranks
            ref={(r['id'],int(r['rank'])):r for r in old('attempts',split,'A_'+arm)}
            poses={r['id']:r for r in old('pnp',split,'A_'+arm)}
            assert len(runs)==len(ranks)==len(poses)==40 and len(ref)==200
            hits=[]; diff=[]; insufficient=0
            for i,row in enumerate(runs):
                q=idx['q'][i]
                key=poses[q]
                for a in row['attempts']:
                    before=ref[q,a['rank']]
                    g=idx['g'][idx['slots'][i][a['rank']-1]]
                    assert before['gallery']==g==ranks[q][a['rank']-1]
                    assert a['status']==before['status'] and a['matches']==int(before['matches'])
                    insufficient+=a['status']=='INSUFFICIENT_MATCHES'
                    for k,h in [('depth','depth'),('ransac_inliers','ransac'),('inliers','inliers'),('median_px','median_px')]:
                        if before[h]:
                            assert float(a[k])==float(before[h]),(q,g,k)
                j=row['chosen']
                assert (ranks[q][j-1] if j else '')==key['selected']
                if j:
                    estimate=np.array(row['attempts'][j-1]['estimate_c2w'])
                    diff.append(float(np.max(np.abs(estimate-np.array(json.loads(key['estimated_c2w']))))))
                    t,r=pose_error(estimate,truth[q])
                    assert int(key['hit'])==int(t<=.5 and r<=30.)
                    if t<=.5 and r<=30.:
                        hits.append(q)
                else:
                    assert not int(key['hit']) and not key['estimated_c2w']
            out[split+'_'+arm]=dict(n=40,pairs=200,full_rank_agree=True,hits=sorted(hits),solved=len(diff),
                                      max_matrix_abs=max(diff,default=None),insufficient=insufficient,
                                      sealed=seal,rank_size=len(next(iter(ranks.values()))))
            print(split,arm,len(hits),len(diff),max(diff),insufficient)
            assert max(diff)==0
    write(root/'regression.json',out)


if __name__=='__main__':
    recount(Path(sys.argv[1]))
