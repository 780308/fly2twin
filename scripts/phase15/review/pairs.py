from base import *
def lookup(depth,pts):
 x,y=np.floor(pts+.5).astype(int).T; inside=(x>=1)&(x<639)&(y>=1)&(y<479);x=x.clip(1,638);y=y.clip(1,478)
 patch=np.array([depth[y+v,x+u] for v in [-1,0,1] for u in [-1,0,1]])
 v=depth[y,x].astype(float); good=np.isfinite(patch).all(0)&(patch.min(0)>0)
 status=np.select([~inside,~good,np.ptp(patch,axis=0)>2*(.02+.01*v)],[1,2,3],0)
 return v,status
def transfer(uv,d1,d2,p1,p2):
 dv,mask=lookup(d1,uv);v=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T
 trans=np.linalg.inv(p2)@p1;xyz=(v*np.nan_to_num(dv)[:,None])@trans[:3,:3].T+trans[:3,3]
 xy=xyz@K.T; uv2=xy[:,:2]/np.maximum(xy[:,2:],1e-6);v2,status=lookup(d2,uv2);dz=xyz[:,2]-v2;tol=.02+.01*xyz[:,2].clip(0)
 bad=np.select([mask>0,(xyz[:,2]<=0)|(status==1),status>0,dz>tol,dz< -tol],[mask,4,status,5,6],0)
 return uv2,bad
def good_cells(uv):return len(set(map(tuple,np.clip((uv//[160,120]).astype(int),0,3))))
def verify(nm,order,world,diag=True):
 path=formal/'match'/nm;sol=formal/('intervene' if diag else 'solve')/nm;dst=formal/'scored/confirm'/nm
 ix=read(path/'index.json');m=np.load(path/'matches.npz'); points=m['points'];slot=m['slots'];off=np.r_[0,m['counts'].ravel().cumsum()]; qids,gids=ix['q'],ix['g']; ids={q:[gids[x] for x in row] for q,row in zip(qids,slot)}
 assert ids==order
 raw=(path/'pixels/result').open('rb'); rr,ns,times,usage=[np.load(raw) for _ in range(4)];assert not raw.read(1)
 order1=np.asarray(ix['order']); off_native=np.r_[0,ns.cumsum()];mapping=np.argsort(order1)
 pack=read(sol/'pnp/result'); corr=np.load(dst/'correspondence.npz')
 matched=Counter(); outcomes={}; enough_by_query=[]; corr_by_query=[]
 gp=np.array([G[k] for k in gids]); a=adir if diag else wdir
 arrays=[points,m['counts'],slot,K,gp,np.stack([z(a,g) for g in gids]),np.stack([z(wdir,g) for g in gids]) if diag else np.empty(0),m['grid']]
 assert shp(arrays)==read(sol/'pnp/audit.json')['input_sha256']; del arrays
 assert shp([imgs(qdir,qids),imgs(wdir if world else adir,gids),np.c_[np.repeat(np.arange(40),5),slot.ravel()][order1]])==read(path/'pixels/audit.json')['input_sha256']
 for i,q in enumerate(qids):
  per=[]; nc=[]
  for j,g in enumerate(ids[q]):
   k=5*i+j;sl=slice(off[k],off[k+1]);p=points[sl]; nativeid=mapping[k];native=rr[off_native[nativeid]:off_native[nativeid+1]]
   if nm.endswith('_X'):
    qh=set();gh=set();ks=[]
    for n in np.argsort(-native[:,4],kind='stable'):
     x,y,u,v=coords=tuple(np.floor(native[n,:4]+.5).astype(int))
     if min(coords)<0 or x>=640 or u>=640 or y>=480 or v>=480 or (x,y) in qh or (u,v) in gh:continue
     qh.add((x,y));gh.add((u,v));ks.append(n)
     if len(ks)==2048:break
    native=native[ks]
   assert np.array_equal(native,p)
   qz=z(qdir,q);gz=z(wdir,g);f,fr=transfer(p[:,:2],qz,gz,Q[q],G[g]);b,br=transfer(p[:,2:4],gz,qz,G[g],Q[q])
   reason=np.where(fr,fr,br); e=np.maximum(np.linalg.norm(f-p[:,2:4],axis=1),np.linalg.norm(b-p[:,:2],axis=1));good=(reason==0)&(e<=3)
   assert np.array_equal(corr['reason'][sl],reason) and np.array_equal(corr['valid'][sl],good)
   cells=good_cells(p[good,:2]);per.append(good.sum()>=12 and cells>=4);nc.append(good.sum());matched.update({'N':len(p),'native':len(rr[off_native[nativeid]:off_native[nativeid+1]]),'judged':sum(reason==0),'correct':sum(good)})
   x,y=np.floor(p[:,2:4]+.5).astype(int).T;za=z(a,g)[y,x];zw=gz[y,x];av=(za>0)&np.isfinite(za);wv=(zw>0)&np.isfinite(zw);near=wv&(zw<.5);joint=(za>=.5)&(za<=6)&(zw>=.5)&(zw<=6);masks={'native':av}
   if diag:masks.update(world=wv,common_A=joint,common_W=joint,fill=av|wv,near=near,fill_near=av|near,blind_only=near&~av)
   for name,mask in masks.items():
    rec=pack[name][i]['attempts'][j];assert rec['depth']==mask.sum() and rec['index_sha']==h(np.flatnonzero(mask).astype('<i4').tobytes())
  enough_by_query.append(any(per));corr_by_query.append(max(nc))
 for mode,rows in pack.items():
  c=Counter(); by=Counter();st=Counter();poses=[]
  for i,(q,row) in enumerate(zip(qids,rows)):
   ats=row['attempts'];st.update([a['status'] for a in ats]); ok=sorted([v for v in ats if v['status']=='SOLVED'],key=lambda v:(-v['inliers'],v['median_px'],v['rank']));assert row['chosen']==(ok[0]['rank'] if ok else 0)
   if ok:
    t,r=gate(np.array(ok[0]['estimate_c2w']),Q[q]);c['correct' if t<=.5 and r<=30 else 'wrong']+=1;c['strict']+=bool(t<=.05 and r<=5);c['severe']+=bool(t>1 or r>60);by[q.split('_')[0]]+=int(t<=.5 and r<=30)
   else:c['none']+=1
  obs=read(dst/'summary.json')[mode];assert all(c[k]==obs[k] for k in ('correct','wrong','none','strict','severe'));outcomes[mode]=(c['correct'],c['wrong'])
  if mode=='native':baseline=(dict(c),dict(by),dict(st))
 print(nm,dict(matched),'sufficient_q',sum(enough_by_query),'median_best_correct',np.median(corr_by_query),'baseline',baseline,'by_depth',outcomes,flush=True)
fixed=read(formal/'fixed.json')
for nm,world in [('Wfix_SIFT',True),('M90_SIFT',False),('Wfix_X',True),('M90_X',False)]:verify(nm,fixed,world)
for nm in ('W_SIFT','W_X'):verify(nm,{k:v[:5] for k,v in read(formal/'rank/W/ranks.json')['ranking'].items()},True,False)
