"""Score sealed reverse-cross and controls. No inference."""
import argparse
import numpy as np
from scripts.phase12.runtime import read,write,files,sha
from scripts.phase15.geometry import pose_error
from .freeze import L,R,D


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='cross_001')
    root=R/'room'/ap.parse_args().run
    seal=read(root/'seal.json')
    assert seal['checks']==sha(root/'checks.json') and seal['input_sha']==sha(root/'input.json')
    checks=read(root/'checks.json')
    assert len(checks)==8 and all(v['hashes']==files(root/k) for k,v in checks.items())
    assert all(v==files(root/'rank'/k) for k,v in seal['rank'].items())
    gt={r['id']:np.array(r['c2w']) for r in read(L/'confirm_low.json')['frames']}
    summary={}
    for key in checks:
        idx=read(root/key/'match/index.json')
        rows=read(root/key/'solve/pnp/result')['native']
        assert set(idx['q'])==set(gt) and len(rows)==40
        win=[]
        for q,slots,r in zip(idx['q'],idx['slots'],rows,strict=True):
            i=r['chosen']
            if not i:
                win.append([0,0,1,0,0])
                continue
            t,a=pose_error(np.array(r['attempts'][i-1]['estimate_c2w']),gt[q])
            correct=t<=.5 and a<=30
            win.append([correct,not correct,0,t<=.05 and a<=5,t>1 or a>60])
        summary[key]=np.sum(win,axis=0).tolist()
        print(key,summary[key])
    write(D/'evidence/tables/cross.json',dict(run=root.name,seal=sha(root/'seal.json'),
          fields=['correct','wrong','no_pose','strict','severe'],values=summary,
          pilot=read(R/'room/pilot_001/score.json'),
          comparisons={k:{n:v for n,v in r.items() if n!='hashes'} for k,r in checks.items()}))


if __name__=='__main__':
    main()
