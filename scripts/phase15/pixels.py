"""Pair-only worker. Return native (qx,qy,gx,gy,score) and timings. No depth."""
import os
import sys
import time

import cv2
import numpy as np


def sift(query, gallery, pairs):
    import pnp
    detector = cv2.SIFT_create(pnp.CONFIG['max_features'])
    cache = {}
    def get(bank, i):
        if (bank,i) not in cache:
            cache[bank,i] = pnp.features(detector,(query,gallery)[bank][i])
        return cache[bank,i]
    def one(i,j):
        q,d = get(0,i)
        g,e = get(1,j)
        u,v=pnp.match(d,e).T
        if not len(u):
            return np.empty((0,5),float)
        return np.column_stack((q[u],g[v],-np.linalg.norm(d[u]-e[v],axis=1)))
    return one, lambda: (0,0)


def loftr(query, gallery, pairs):
    import torch
    import kornia
    from kornia.feature import LoFTR
    assert kornia.__version__=='0.8.2'
    device='cuda' if os.environ['CUDA_VISIBLE_DEVICES'] else 'cpu'
    torch.manual_seed(13)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    net=LoFTR(pretrained=None)
    net.load_state_dict(torch.load('/model/indoor.ckpt',map_location='cpu',weights_only=True)['state_dict'],strict=True)
    net.eval().to(device)
    def grey(image):
        return torch.from_numpy(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY))[None,None].to(device).float()/255
    @torch.inference_mode()
    def one(i,j):
        result=net({'image0':grey(query[i]),'image1':grey(gallery[j])})
        return np.column_stack([result[k].cpu().numpy() for k in ('keypoints0','keypoints1','confidence')])
    def usage():
        return (torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()) if device=='cuda' else (0,0)
    return one,usage


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    f=sys.stdin.buffer
    q,g,pairs=[np.load(f,allow_pickle=False) for _ in range(3)]
    assert not f.read(1) and q.dtype==g.dtype==np.uint8 and q.shape[1:]==g.shape[1:]==(480,640,3)
    start=time.perf_counter()
    one,usage={'SIFT':sift,'X':loftr}[sys.argv[1]](q,g,pairs)
    load=time.perf_counter()-start
    values,counts,seconds=[],[],[]
    for i,j in pairs:
        start=time.perf_counter()
        data=one(i,j)
        seconds.append(time.perf_counter()-start)
        assert data.shape[1:]==(5,) and np.all(np.isfinite(data))
        counts.append(len(data))
        values.append(data)
    for a in (np.concatenate(values),np.array(counts),np.array(seconds),np.array([load,*usage()])):
        np.save(sys.stdout.buffer,a,allow_pickle=False)


if __name__=='__main__':
    main()
