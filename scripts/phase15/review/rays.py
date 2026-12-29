from base import *
import ctypes as ct,struct,io,os
lib=ct.CDLL(os.environ.get('PHASE15_TRIANGLES_SO',str(P(__file__).with_name('triangles.so').resolve())))
ptr=ct.c_void_p
lib.hits.argtypes=[ptr,ptr,ct.c_int,ptr,ptr,ct.c_int,ct.c_double,ct.c_double,ptr];lib.hits.restype=None
def glb():
 path=prep/'source/skokloster-castle.glb';buf=path.read_bytes(); assert h(buf)=='b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56'
 n,t=struct.unpack_from('<II',buf,12);doc=json.loads(buf[20:20+n]);start=28+n;d=memoryview(buf)[start:]
 def view(j):
  v=doc['bufferViews'][j];i=v.get('byteOffset',0);return d[i:i+v['byteLength']]
 def acc(j,dtype,n):
  a=doc['accessors'][j];return np.frombuffer(view(a['bufferView']),dtype,offset=a.get('byteOffset',0),count=a['count']*n).reshape(-1,n)
 pm=doc['meshes'][0]['primitives'][0]; geom=acc(pm['attributes']['POSITION'],'<f4',3);tri=acc(pm['indices'],'<u4',1).reshape(-1,3);uv=acc(pm['attributes']['TEXCOORD_0'],'<f4',2)
 img=doc['images'][doc['textures'][0]['source']]
 return geom,tri,uv,np.asarray(Image.open(io.BytesIO(view(img['bufferView'])))),False
def ply():
 d=root/'build_001/build/M90';p=d/'survey/registered_rgbd_tsdf.ply';f=p.open('rb');nv=nf=0
 while True:
  line=f.readline().decode().strip()
  if line.startswith('element vertex'):nv=int(line.split()[-1])
  if line.startswith('element face'):nf=int(line.split()[-1])
  if line=='end_header':break
 v=np.fromfile(f,dtype=[('xyz','<f8',(3,)),('n','<f8',(3,)),('c','u1',(3,))],count=nv)
 face=np.fromfile(f,dtype=[('n','u1'),('idx','<u4',(3,))],count=nf)
 uv=np.load(d/'layout/layout.npz');assert (face['n']==3).all() and np.array_equal(face['idx'],uv['faces'])
 atlas=root/'build_001/package/M90/scene/appearance.png';assert h(atlas.read_bytes())==h((d/'layout/rgb.png').read_bytes())
 return v['xyz'],face['idx'],uv['uv'],np.asarray(Image.open(atlas)),True
def bilinear(im,uv,a):
 if a: uv=np.array([uv[0],1-uv[1]])
 p=uv*[im.shape[1],im.shape[0]]-.5;i,j=np.floor(p).astype(int);u,v=p-[i,j]
 if a: u,v=np.rint(np.array([u,v])*32)/32
 vals=np.stack([im[(j+y)%im.shape[0],(i+x)%im.shape[1]] for x,y in [(0,0),(1,0),(0,1),(1,1)]])/255
 linear=np.where(vals<=.04045,vals/12.92,((vals+.055)/1.055)**2.4);val=np.dot([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],linear)
 return np.rint(255*np.where(val<=.0031308,12.92*val,1.055*val**(1/2.4)-.055)).astype(int)
for name,source in [('W',glb),('M90',ply)]:
 xyz,face,uv,tex,a=source();v=np.ascontiguousarray(xyz,'<f8');f=np.ascontiguousarray(face,'<u4')
 samples=[];locations=[];dirs=[]
 keys=['g000_h018','g037_h018','g045_h018','g052_h018','g094_h018','confirm0_00_h018','confirm2_09_h018']
 for k in keys:
  pose=(G|Q)[k]
  path=((adir if k in G else root/'build_001/observe/M90/confirm') if a else (wdir if k in G else qdir))
  im=img(path,k);zmap=z(path,k)
  for x,y in [(64,59),(320,240),(486,400),(200,295)]:
   dirs.append(pose[:3,:3]@(np.linalg.inv(K)@[x,y,1.]));locations.append(pose[:3,3]);samples.append((k,x,y,zmap[y,x],im[y,x]))
 origins=np.array(locations);directions=np.array(dirs);out=np.zeros((len(samples),4));lib.hits(v.ctypes.data,f.ctypes.data,len(f),origins.ctypes.data,directions.ctypes.data,len(samples),.05 if a else 0,10 if a else 1e4,out.ctypes.data)
 dz=[];rgb=[];nhit=0
 for row,(k,x,y,obsz,obsrgb) in zip(out,samples):
  ix=int(row[0]);depth=row[1];assert (ix<0)==(obsz==0)
  if ix<0:color=np.zeros(3,int)
  else:
   nhit+=1;w=np.array([1-row[2]-row[3],row[2],row[3]]); st=w@(uv[ix] if a else uv[face[ix]]);color=bilinear(tex,st,a)
  dz.append(abs(depth-obsz));rgb.append(max(abs(color-obsrgb)))
 print(name,len(samples),'hits',nhit,'max z_m',max(dz),'RGB channel max/median',max(rgb),np.median(rgb),flush=True)
 assert max(dz)<.001 and max(rgb)<=4
