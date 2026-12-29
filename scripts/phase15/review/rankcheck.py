from base import *
import torch,torchvision
from torch.nn import functional as F
torch.set_num_threads(3);wfile=root.parents[1]/'models/torch/hub/checkpoints/alexnet-owt-7be5be79.pth'
assert h(wfile.read_bytes())=='7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
model=torchvision.models.alexnet(weights=None);model.load_state_dict(torch.load(wfile,map_location='cpu',weights_only=True));net=torch.nn.Sequential(model.features,model.avgpool).eval()
@torch.inference_mode()
def embedding(arr):
 feat=[]
 for a in np.array_split(arr,np.r_[8:len(arr):8]):
  x=torch.from_numpy(a).permute(0,3,1,2).float()/255
  x=F.interpolate(x,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
  x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
  feat.append(F.normalize(net(x).reshape(len(a),-1)).numpy())
 return np.vstack(feat)
q=np.array(sorted(Q));g=np.array(sorted(G));qa=imgs(qdir,q);qemb=embedding(qa)
for arm,d in [('M90',adir),('W',wdir),('H',root/'build_001/observe/H/gallery'),('M36',root/'build_001/observe/M36/gallery')]:
 p=formal/'rank'/arm;manifest=read(p/'ranks.json'); au=read(p/'rank/audit.json');ga=imgs(d,g);avail=np.flatnonzero(ga.any((1,2,3)));rng=np.random.default_rng(918286);qi=rng.permutation(40);gi=rng.permutation(avail);assert qi.tolist()==manifest['opaque_q'] and gi.tolist()==manifest['opaque_g']
 assert shp([qa[qi],ga[gi]])==au['input_sha256']; assert h((p/'rank/result').read_bytes())==au['sha256']
 sf=(p/'rank/result').open('rb'); raw_order,raw_score,selftest=[np.load(sf) for _ in range(3)];assert len(sf.read())==0
 ge=embedding(ga);ss=qemb[qi]@ge[gi].T
 oo=np.argsort(-ss,axis=1,kind='stable');top5eq=(oo[:,:5]==raw_order[:,:5]).all();full=(oo==raw_order).all()
 assert full and top5eq and np.allclose(ss,np.take_along_axis(raw_score,np.argsort(raw_order,axis=1),axis=1),rtol=0,atol=1e-6)
 eligible_rank=[];best=[];gap=[];eligible_counts=[];rank1=[];rank5=[];width=[]
 for i,j in enumerate(qi):
  rr=g[gi[raw_order[i]]];assert list(rr)==manifest['ranking'][q[j]];ok=[]
  for k,o in enumerate(rr):
   t,r=gate(Q[q[j]],G[o])
   if t<=.5 and r<=30:ok.append(k)
  assert ok;eligible_counts.append(len(ok));p0=ok[0];eligible_rank.append(p0+1);best.append((q[j],rr[0],rr[p0],float(raw_score[i,0]),float(raw_score[i,p0]),p0+1));gap.append(raw_score[i,0]-raw_score[i,p0]);rank1.append(rr[0]);rank5+=list(rr[:5])
 print(arm,'rank_input_npySHA=PASS, self, n/top1,top5',selftest.tolist(),len(q),sum(np.array(eligible_rank)==1),sum(np.array(eligible_rank)<=5),'best_eligible min/med/max',np.quantile(eligible_rank,[0,.5,1]).tolist(),'full permutation eq',full,'top5eq',top5eq,'max cosine diff',float(abs(ss-np.take_along_axis(raw_score,np.argsort(raw_order,axis=1),axis=1)).max()),'top1 unique',len(set(rank1)),'top5 unique',len(set(rank5)),'top1_freq',Counter(rank1).most_common(3),'margin best eligible',np.quantile(gap,[0,.5,1]).tolist(),'example',sorted(best)[0],flush=True)
