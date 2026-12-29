"""Arbitrary independent candidates, without any roster or query labels."""
import json
import sys
import time

import cv2
import numpy as np
import solve


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    f=sys.stdin.buffer
    points,counts,slots,K,poses,z=[np.load(f,allow_pickle=False) for _ in range(6)]
    if (f.read(1) or slots.ndim!=1 or slots.shape!=counts.shape or len(points)!=counts.sum()
            or (counts<0).any() or not (0<=slots.min()<=slots.max()<len(poses)==len(z))
            or z.shape[1:]!=(480,640) or poses.shape[1:]!=(4,4) or K.shape!=(3,3)
            or points.shape[1:]!=(5,) or not np.isfinite(points).all()):
        raise ValueError('Invalid PnP stream')
    rows=[]
    start=0
    for size,j in zip(counts,slots,strict=True):
        t=time.perf_counter()
        row=solve.attempt(points[start:start+size],z[j],poses[j],K)
        row.update(pnp_s=time.perf_counter()-t)
        rows.append(row)
        start+=size
    json.dump(rows,sys.stdout,allow_nan=False)


if __name__=='__main__':
    main()
