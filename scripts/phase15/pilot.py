"""No evaluated cameras, only a calibration texture and a known image displacement."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scripts.phase12.runtime import sha,write
from .anonymous import stream


def sample(texture,out):
    im=np.asarray(Image.open(texture).convert('RGB'))
    shift=np.array([24.,-16.])
    warped=cv2.warpAffine(im,np.c_[np.eye(2),shift],(640,480))
    data=[im[None],np.stack([warped,im]),np.array([[0,0],[0,1],[0,0]])]
    summary={'texture_sha256':sha(texture),'dx_dy_px':shift.tolist()}
    for kind in ['SIFT','X']:
        with stream(out/kind,kind,data).open('rb') as f:
            values,counts,seconds,usage=[np.load(f,allow_pickle=False) for _ in range(4)]
        checks=[]
        for i,points in enumerate(np.split(values,counts.cumsum()[:-1])):
            e=np.linalg.norm(points[:,2:4]-points[:,:2]-(shift if i!=1 else 0),axis=1)
            assert (e<=3).sum()>=12 and np.median(e)<1
            checks.append(dict(n=len(e),p50=float(np.median(e)),p90=float(np.quantile(e,.9)),within3=int((e<=3).sum())))
        summary[kind]=dict(checks=checks,seconds=seconds.tolist(),load_s=usage[0],
                           peak_allocated_mib=usage[1]/2**20,peak_reserved_mib=usage[2]/2**20)
        print(kind,summary[kind],flush=True)
    write(out/'result.json',summary)


if __name__=='__main__':
    sample(*(Path(x).resolve() for x in sys.argv[1:]))
