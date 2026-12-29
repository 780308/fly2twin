"""Small fixed-candidate regression. Score in a fresh process after solving."""
import sys
from pathlib import Path
import subprocess
import numpy as np
from scripts.phase12.runtime import REPO,sha,read,write
from .intake import old
from .geometry import pose_error
from .replay import matches, solve

CASES=['confirm0_04_h018','confirm2_00_h018','confirm3_00_h018']
LISTS=REPO/'study/phase14/lists'


def run(out,run):
    pairs=read(REPO/'study/phase15/evidence/locks/frozen_pairs.json')['confirm']
    args={k:[g for q,rank,g in pairs if q==k] for k in CASES}
    lib=run/'observe/dev/A_M90/gallery'
    matches(out,'SIFT',run/'capture/confirm/data',lib,args)
    solve(out,out,LISTS/'gallery_low.json',lib)
    subprocess.run([sys.executable,'-B','-m','scripts.phase15.demo',str(out)],check=True)


def judge(out):
    sealed=read(out/'seal.json')
    assert sealed['output']==sha(out/'pnp/result')
    idx=read(out/'index.json')
    truth={r['id']:np.array(r['c2w']) for r in read(LISTS/'confirm_low.json')['frames']}
    historical={(r['id'],int(r['rank'])):r for r in old('attempts','confirm','A_M90')}
    result={}
    for i,r in enumerate(read(out/'pnp/result')['native']):
        key=idx['q'][i]
        rows=r['attempts']
        for a in rows:
            ref=historical[key,a['rank']]
            a['gallery']=idx['g'][idx['slots'][i][a['rank']-1]]
            assert (a['gallery'],a['matches'],a['status'])==(ref['gallery'],int(ref['matches']),ref['status'])
        errors=pose_error(np.array(rows[r['chosen']-1]['estimate_c2w']),truth[key]) if r['chosen'] else None
        result[key]=dict(matches=[a['matches'] for a in rows],inliers=[a.get('inliers',0) for a in rows],
                         galleries=[a['gallery'] for a in rows],rank=r['chosen'],errors=errors,
                         hit=bool(errors and errors[0]<=.50 and errors[1]<=30))
    print(result)
    write(out/'recount.json',result)


if __name__=='__main__':
    (run if len(sys.argv)==3 else judge)(*(Path(p).resolve() for p in sys.argv[1:]))
