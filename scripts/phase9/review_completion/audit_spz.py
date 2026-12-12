"""Independently decompress full SPZ v3 and compare fields with the lossless T3 PLY."""
import gzip
import json
import struct
import numpy as np
from audit_assets import A,B,T3,hd,ply

file=B/'t3_spz_001/T3_full_sh3.spz'
raw=gzip.decompress(file.read_bytes())
magic, version, n, degree, frac, flags, reserved=struct.unpack_from('<4sIIBBBB',raw)
assert (magic,version,degree)==(b'NGSP',3,3)
vertices, info=ply(T3/'gaussians.ply')
assert len(vertices)==n
sizes={'xyz':9,'alpha':1,'dc':3,'scale':3,'quat':4,'sh_rest':3*degree*(degree+2)}
start=16
segments={}
for key, stride in sizes.items():
    value=np.frombuffer(raw,dtype='u1',offset=start,count=n*stride).reshape(n,stride)
    assert len(value)==n
    segments[key]=value
    start+=n*stride
assert start==len(raw)

def vals(keys):
    return np.column_stack([vertices[k] for k in keys])

def dist(values):
    return np.percentile(values,[50,95,100]).tolist()

lo,mid,hi=segments['xyz'].reshape(n,3,3).astype('i4').transpose(2,0,1)
nums=lo|(mid<<8)|(hi<<16)
nums=(nums^0x800000)-0x800000
xyz=nums.astype('f4')/(1<<frac)
coord=np.abs(xyz-vals('xyz'))
sh_q=segments['sh_rest'].reshape(n,degree*(degree+2),3)
sh=(sh_q.astype('i2')-128.)/128.
true_sh=vals([f'f_rest_{i}' for i in range(45)]).reshape(n,3,15).transpose(0,2,1)
true_quats=vals([f'rot_{i}' for i in (1,2,3,0)]).astype('f8')
true_quats/=np.linalg.norm(true_quats,axis=1)[:,None]
rot=segments['quat'].view('<u4').ravel(); omitted=rot>>30
forms=np.stack([(rot>>i)&0x3ff for i in (20,10,0)],axis=1)
other=np.where(forms&512,-1.,1.)*(forms&511)*np.sqrt(.5)/511
coords=np.empty_like(true_quats)
for i in range(4):
    row=omitted==i
    coords[row,i]=np.sqrt(np.maximum(0.,1-np.linalg.norm(other[row],axis=1)**2))
    coords[np.ix_(row,np.arange(4)!=i)]=other[row]
angle=np.rad2deg(2*np.arccos(np.minimum(1.,np.abs(np.einsum('ij,ij->i',true_quats,coords)))))
alpha_q=segments['alpha'][:,0].astype('f4')/255
alph=1/(1+np.exp(-vertices['opacity']))
assert coord.max() <= (0.5/(1<<frac))+1e-6
assert np.max(np.abs(alpha_q-alph))<=.5/255+1e-6
assert angle.max()<.5
result={'source_SpZ_SHA256':hd(file),'source_PLY_SHA256':info['SHA256'],'magic':magic.decode(),'version':version,'n':n,'sh_degree':degree,'fractional_bits':frac,'flags':flags,'reserved':reserved,'compressed_file_bytes':file.stat().st_size,'uncompressed_full_file_bytes':len(raw),'uncompressed_payload_bytes':start-16,'payload_bytes_by_field':{key:stride*n for key,stride in sizes.items()},'XYZ_absolute_quantization_error_m_P50_P95_max':dist(coord),'alpha_error_P50_P95_max':dist(np.abs(alpha_q-alph)),'sign_invariant_quaternion_angle_error_deg_P50_P95_max':dist(angle),'sh_per_band':{},'complete':True}
for band,(a,b) in enumerate([(0,3),(3,8),(8,15)],start=1):
    quant=sh_q[:,a:b]; obs=sh[:,a:b]; expected=true_sh[:,a:b];
    result['sh_per_band'][band]={'all_channel_scalar_count':int(quant.size),'nonzero_encoded_coefficients':int(np.count_nonzero(quant!=128)),'absolute_error_P50_P95_max':dist(np.abs(expected-obs)),'endpoint_bin_coefficients':int(np.count_nonzero((quant==0)|(quant==255)))}
    assert result['sh_per_band'][band]['nonzero_encoded_coefficients']>0
(A/'spz_independent.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
