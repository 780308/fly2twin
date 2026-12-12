"""Convert a full TUM PLY into one or several lossless ParticleField prims."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from pxr import Sdf, Usd, UsdGeom
from usd_convert_gsplat import read_ply, write_gaussian_splat_usd


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def build(ply, base, out, n):
    out.mkdir(parents=True, exist_ok=True)
    meta=json.loads((base/'package_receipt.json').read_text())
    for name, hashed in meta['sha256'].items():
        if sha(base/name)!=hashed:
            raise ValueError(name)
        shutil.copyfile(base/name, out/name)
    shutil.copyfile(out/'tum_patrol.usda',out/'scene.usda')
    stage=Usd.Stage.Open(str(out/'scene.usda'))
    UsdGeom.Imageable.Get(stage,'/World/RealRoom/Surface').MakeInvisible()
    root=UsdGeom.Xform.Define(stage,'/World/TUMParticleField')
    scan=read_ply(str(ply))
    count=len(scan.positions)
    prims=[]
    for i,indices in enumerate(np.array_split(np.arange(count), n)):
        item=copy.copy(scan)
        if n>1:
            for key, value in vars(scan).items():
                if isinstance(value,np.ndarray) and value.ndim and len(value)==count:
                    setattr(item,key,value[indices])
        item.count = len(indices)
        name=f'Room{i}'
        filename=name+'.usdc'
        write_gaussian_splat_usd(item,str(out/filename), source_file=ply.name, prim_name=name, up_axis='Z')
        p=stage.DefinePrim(root.GetPath().AppendChild(name))
        p.GetReferences().AddReference('./'+filename,'/'+name)
        prims.append(str(p.GetPath()))
        del item
    stage.GetRootLayer().Save()
    check=Usd.Stage.Open(str(out/'scene.usda'))
    sizes=[len(check.GetPrimAtPath(k).GetAttribute('positions').Get()) for k in prims]
    if sum(sizes)!=count:
        raise ValueError('Lost particles on reopen')
    meta.update(representation='full SH3 native particle fields', stage='scene.usda', prims=prims,
                particles_per_prim=sizes, ply_sha256=sha(ply))
    meta['sha256']={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!='package_receipt.json'}
    (out/'package_receipt.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
