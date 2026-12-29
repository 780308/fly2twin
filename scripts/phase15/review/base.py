from pathlib import Path as P
from collections import Counter
from functools import lru_cache
import json,hashlib,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
root=P('/home/dongxianghong/projects/fly2twin_work/phase15_task_real2sim/room')
prep=root/'prep_001';formal=root/'formal_001/confirm';capture=prep/'capture_001'
read=lambda p:json.loads(p.read_bytes())
h=lambda b:hashlib.sha256(b).hexdigest()
qdir=capture/'confirm';wdir=capture/'gallery_low';adir=root/'build_001/observe/M90/gallery'
G={r['id']:np.array(r['c2w']) for r in read(prep/'lists/gallery_low.json')['frames']}
Q={r['id']:np.array(r['c2w']) for r in read(prep/'lists/confirm_low.json')['frames']}
K=np.array([[420,0,319.5],[0,420.,239.5],[0,0,1.]])
def gate(p,q):
 dt=float(np.linalg.norm(p[:3,3]-q[:3,3]));dr=float(np.degrees(Rotation.from_matrix(np.linalg.inv(p[:3,:3])@q[:3,:3]).magnitude()));return dt,dr
def img(p,i):return np.asarray(Image.open(p/'rgb'/f'{i}.png'))
def imgs(p,ids):return np.stack([img(p,k) for k in ids])
def z(p,i):return np.load(p/'z'/f'{i}.npy',mmap_mode='r')
def shp(m):
 class Sink:
  def __init__(self):self.digest=hashlib.sha256()
  def write(self,x):self.digest.update(x)
 s=Sink()
 for v in m:np.save(s,v,allow_pickle=False)
 return s.digest.hexdigest()
