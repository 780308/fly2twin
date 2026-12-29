"""Reverse-cross pilot with the XV unmodified pixel workers."""
import time
import numpy as np
from scripts.phase12.runtime import read, write, sha, revision, now
from scripts.phase15 import replay
from .freeze import L, F, R, LOCK


def main():
    root=R/'room/pilot_001'
    root.mkdir(parents=True)
    lock=read(LOCK/'development.json')
    cap=L.parent/'capture_001'
    query=cap/'confirm'
    gallery=F/'room/build_001/observe/M90/gallery'
    ids=lock['room']['pilot']
    print('W to A (local RGB and z)',ids,flush=True)
    start=time.monotonic()
    rank=replay.rankings(root/'W',query,cap/'gallery_low')
    old=F/'room/formal_001/confirm/rank/W'
    assert rank==read(old/'ranks.json')['ranking']
    assert sha(root/'W/rank/result')==sha(old/'rank/result')
    pairs={k:rank[k][:5] for k in ids}
    write(root/'pilot.json',dict(git=revision(),lock=sha(LOCK/'development.json'),
                                 pairs=pairs,ranking=sha(root/'W/rank/result')))
    for kind in ('X','SIFT'):
        match=root/kind/'match'
        solve=root/kind/'solve'
        replay.matches(match,kind,query,gallery,pairs)
        replay.solve(solve,match,L/'gallery_low.json',gallery)
        idx=read(match/'index.json')
        preds=read(solve/'pnp/result')['native']
        ms=np.mean(idx['seconds'])*1000
        print(kind,'n=10 mean matching ms',ms,'gpu peak/reserved MiB',idx['peak_mib'],
              idx['reserved_mib'],'pnp ms/pair',100*sum(r['seconds'] for r in preds),flush=True)
    write(root/'seal.json',dict(time=now(),seconds=time.monotonic()-start,
          hashes={k:sha(root/k/'solve/pnp/result') for k in ('X','SIFT')}))


if __name__=='__main__':
    main()
