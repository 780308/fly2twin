"""Open development truth only after both pilot tools have sealed their poses."""
import numpy as np
from scripts.phase12.runtime import read,sha,write
from scripts.phase15.geometry import pose_error
from .freeze import L,R

def main():
    root=R/'room/pilot_001'
    receipt=read(root/'seal.json')
    for k,v in receipt['hashes'].items():
        assert v==sha(root/k/'solve/pnp/result')
    gt={r['id']:np.array(r['c2w']) for r in read(L/'confirm_low.json')['frames']}
    out=[]
    for kind in ('X','SIFT'):
        idx=read(root/kind/'match/index.json')
        rows=read(root/kind/'solve/pnp/result')['native']
        for q,pool,r in zip(idx['q'],idx['slots'],rows,strict=True):
            i=r['chosen']
            g=idx['g'][pool[i-1]] if i else None
            t,a=pose_error(np.array(r['attempts'][i-1]['estimate_c2w']),gt[q]) if i else (None,None)
            out.append(dict(kind=kind,q=q,g=g,rank=i,t_m=t,angle_deg=a,
                            state='NO_POSE' if not i else 'CORRECT' if t<=.5 and a<=30 else 'WRONG'))
            print(out[-1])
    write(root/'score.json',out)


if __name__=='__main__':
    main()
