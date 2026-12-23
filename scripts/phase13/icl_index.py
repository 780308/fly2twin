import cv2,numpy as np,sys
from pathlib import Path
from functools import lru_cache
p=Path(sys.argv[1])
q=np.loadtxt(p/'livingRoom0n.gt.sim').reshape(-1,3,4)
@lru_cache(maxsize=100)
def depth(i): return cv2.imread(str(p/f'raw/depth/{i}.png'),-1)/5000
def test(a,b,off,sign,ray=False):
 R,t=q[a,:,:3],q[a,:,3]
 y,x=np.mgrid[12:468:7,12:628:7]
 z=depth(a+off)[y,x]
 d=np.stack(((x-319.5)/481.2,(y-239.5)/(sign*480),np.ones_like(z)),axis=-1)
 if ray: z=z/np.linalg.norm(d,axis=-1)
 X=(d*z[...,None])@R.T+t
 Y=(X-q[b,:,3])@q[b,:,:3]
 zz=Y[...,2]
 u=np.rint(Y[...,0]/zz*481.2+319.5).astype(int)
 v=np.rint(Y[...,1]/zz*(sign*480)+239.5).astype(int)
 ok=(u>0)&(v>0)&(u<639)&(v<479)&(zz>.1)
 out=depth(b+off)[v[ok],u[ok]]
 pred=np.linalg.norm(Y[ok],axis=-1) if ray else zz[ok]
 return np.percentile(abs(pred-out),[50,75,90])
Q=[*range(10,310,19),*range(570,1170,21),*range(1457,1492,5)]
for sign in (-1,1):
 for off in [0,1]:
  for ray in (False,True):
   rows=[test(a,a+8,off,sign,ray) for a in Q]
   print(sign,off,ray,len(rows),np.round(1000*np.median(rows,axis=0),4))
