"""D0. Present two coplanar patches at one texel per pixel through the unchanged film material."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, Vt

from scripts.phase11.baseline import read, write, digest


def prepare(work, output):
    old = work / 'phase10_tum_quality_20261212/run_001'
    plan = read(old/'film/formal/dev_plan.json')
    frame = next(f for f in plan['frames'] if f['split'] == 'train')
    source = work/'phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room'/frame['rgb']
    image = np.asarray(Image.open(source).convert('RGB'))
    chart = np.zeros_like(image)
    for i in range(16):
        chart[:120, 40*i:40*(i+1)] = i*17
    for i in range(8):
        chart[120:240, i*80:i*80+80] = [255*((i>>j)&1) for j in range(3)]
    y,x = np.indices((120,160))
    for j, size in enumerate([1,2,4,8]):
        patch = chart[240:,j*160:j*160+160]
        patch[:120] = (((x//size+y//size)%2)*255)[:,:,None]
        patch[120:] = (((x//size)%2)*255)[:,:,None]
    package = output/'package'
    shutil.copytree(old/'display/M-RGB',package)
    Image.fromarray(np.hstack([chart,image])).save(package/'appearance.png')
    stage = Usd.Stage.Open(str(package/'survey_visual.usdc'))
    mesh = UsdGeom.Mesh.Get(stage,'/World/RealRoom/Surface')
    vertices, uv, frames = [], [], []
    for i, label in enumerate(['chart','photo']):
        pose = np.array(frame['pose_camera_to_world_optical'])
        pose[:3,3] += 2*i*pose[:3,0]
        frames.append(dict(frame,label=label,pose_camera_to_world_optical=pose.tolist()))
        for u,v in [(0,0),(0,1),(1,1),(1,0)]:
            vertices.append(pose[:3,:3] @ [(u-.5)*640/525,(v-.5)*480/525,1]+pose[:3,3])
            uv.append(((i+u)/2,1-v))
    points=Vt.Vec3fArray.FromNumpy(np.asarray(vertices,dtype='f'))
    mesh.GetPointsAttr().Set(points)
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
    mesh.GetNormalsAttr().Clear()
    mesh.GetDisplayColorAttr().Clear()
    mesh.GetFaceVertexCountsAttr().Set([4,4])
    mesh.GetFaceVertexIndicesAttr().Set(list(range(8)))
    UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Set(uv)
    stage.GetRootLayer().Save()
    receipt = read(package/'package_receipt.json')
    receipt.update(representation='D0',layout_sha256=None,photo=frame['rgb'],photo_sha256=digest(source))
    for name in receipt['sha256']:
        receipt['sha256'][name]=digest(package/name)
    write(package/'package_receipt.json',receipt)
    shutil.copyfile(old/'film/formal/camera_plan.json', output/'camera_plan.json')
    write(output/'dev_plan.json',dict(plan,frames=frames,scope='Calibration only; two views, no development score'))


def measure(root, take, evidence):
    evidence.mkdir(exist_ok=True,parents=True)
    capture=read(take/'development_capture.json')
    assert capture['dev_plan_sha256']==digest(root/'dev_plan.json')
    chart, photo=np.split(np.asarray(Image.open(root/'package/appearance.png')).astype(float),2,axis=1)
    outputs=[]
    for f in capture['frames']:
        digest(take/f['file'],f['sha256'])
        outputs.append(np.array(Image.open(take/f['file']).convert('RGB'),float))
    got, real=outputs
    def mae(a,b):
        return float(np.abs(a-b).mean())
    gray=[np.median(got[10:110,i*40+6:i*40+34],axis=(0,1)).tolist() for i in range(16)]
    color=[np.median(got[130:230,i*80+8:i*80+72],axis=(0,1)).tolist() for i in range(8)]
    modulation={}
    for i,size in enumerate([1,2,4,8]):
        for k,kind in enumerate(['checker','lines']):
            block=np.s_[248+k*120:352+k*120,i*160+8:i*160+152]
            white=chart[block][:,:,0]>0
            modulation[f'{kind}_{size}']=float((got[block][white].mean()-got[block][~white].mean())/255)
    shifts={f'{x},{y}':mae(real[2:-2,2:-2],photo[2+y:478+y,2+x:638+x]) for y in (-1,0,1) for x in (-1,0,1)}
    result=dict(gray_17i=gray,colors_rgb_bits=color,contrast=modulation,chart_mae=mae(chart,got),photo_mae=mae(photo,real),flipped_y=mae(photo[::-1],real),flipped_x=mae(photo[:,::-1],real),offsets_xy=shifts,source=read(root/'package/package_receipt.json'),capture=capture)
    write(evidence/'d0.json',result)
    Image.fromarray(np.vstack([np.hstack([chart,got]),np.hstack([photo,real])]).astype('uint8')).save(evidence/'d0.webp',lossless=True)
    print(json.dumps({k:v for k,v in result.items() if k not in ['source','capture']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--take',type=Path)
    args=parser.parse_args()
    output=args.work/'phase11_tum_pipeline_quality_20261212/run_001/calibration'
    evidence=Path('study/phase11/evidence')
    print('inputs',args.work,args.take,'outputs',output,evidence.resolve(),flush=True)
    if args.take:
        measure(output,args.take,evidence)
    else:
        prepare(args.work,output)
