from base import *
import cv2
cv2.setNumThreads(2);cv2.ocl.setUseOpenCL(False)
def estimate(p,zz,cp):
 xy=np.floor(p[:,2:4]+.5).astype(int);z0=zz[xy[:,1],xy[:,0]]; valid=np.isfinite(z0)&(z0>0)
 if len(p)<12:return 'INSUFFICIENT_MATCHES',None,None
 if sum(valid)<12:return 'INSUFFICIENT_DEPTH_MATCHES',None,None
 pts=p[valid];rays=np.c_[pts[:,2:4],np.ones(len(pts))]@np.linalg.inv(K).T
 xyz=(rays*z0[valid,None])@cp[:3,:3].T+cp[:3,3];uv=np.ascontiguousarray(pts[:,:2]);cv2.setRNGSeed(13)
 ok,r,t,cons=cv2.solvePnPRansac(xyz,uv,K,None,iterationsCount=1000,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not ok or cons is None:return 'RANSAC_FAILED',None,None
 n=len(cons);th=max(12,.25*len(xyz))
 if n<th:return 'INSUFFICIENT_RANSAC_INLIERS',None,n
 use=cons.ravel();r,t=cv2.solvePnPRefineLM(xyz[use],uv[use],K,None,r,t)
 rot=cv2.Rodrigues(r)[0];pr=cv2.projectPoints(xyz,r,t,K,None)[0].reshape(-1,2);ok=(xyz@rot[2]+t[2,0]>0)&(np.linalg.norm(pr-uv,axis=1)<=3)
 if ok.sum()<th:return 'INSUFFICIENT_REFINED_INLIERS',None,n
 m=np.eye(4);m[:3,:3]=rot.T;m[:3,3]=(-rot.T@t).ravel();return 'SOLVED',m,n
for nm in ('Wfix_SIFT','M90_SIFT','Wfix_X','M90_X','W_SIFT','W_X'):
 loc=formal/'match'/nm;idx=read(loc/'index.json');data=np.load(loc/'matches.npz');offset=np.r_[0,data['counts'].cumsum()];allpoints=data['points']
 world=nm.startswith('W_');gt=read(formal/('solve' if world else 'intervene')/nm/'pnp/result')['native'];nret=0;md=0.
 for i,q in enumerate(idx['q']):
  for j,r in enumerate(gt[i]['attempts']):
   g=idx['g'][idx['slots'][i][j]];k=5*i+j
   pts=allpoints[offset[k]:offset[k+1]];status,pose,ni=estimate(pts,z(wdir if world else adir,g),G[g]);assert r['status']==status and (ni is None or ni==r['ransac_inliers'])
   if pose is not None:
    diff=np.abs(np.array(r['estimate_c2w'])-pose).max();md=max(diff,md);nret+=1;assert diff<1e-9
 print(nm,'attempts',len(gt)*5,'returned',nret,'max native matrix delta',md,flush=True)
