"""Time XIII's original AlexNet in its native batch and ordering."""
import sys
from time import perf_counter
import numpy as np
import torch
from blind import Extractor,rank


def main():
    torch.manual_seed(13)
    torch.set_num_threads(3)
    f=sys.stdin.buffer
    q,g=[np.load(f,allow_pickle=False) for _ in range(2)]
    assert not f.read(1)
    start=perf_counter()
    model=Extractor()
    loaded=perf_counter()
    # Preserve XIII's actual batch boundaries. Never score recomputed singleton embeddings.
    chunks=[]
    times=[]
    for i in range(0,len(q),8):
        tick=perf_counter()
        features=model(q[i:i+8])
        times.extend([(perf_counter()-tick)/len(features)]*len(features))
        chunks.append(features)
    qf=np.concatenate(chunks)
    encoded=perf_counter()
    gf=model(g)
    gallery_done=perf_counter()
    cosine=qf@gf.T
    done=perf_counter()
    order=np.random.default_rng(227).permutation(len(g))
    ranks,_=rank(model(g[order]),gf)
    ctrl=np.asarray([(ranks[:,0]==order).sum(),len(g)])
    timing=np.array([loaded-start,gallery_done-encoded,encoded-loaded,done-gallery_done,0.])
    for a in (cosine,qf,gf,timing,np.asarray(times),ctrl):
        np.save(sys.stdout.buffer,a,allow_pickle=False)


if __name__=='__main__':
    main()
