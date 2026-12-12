"""Convert NVIDIA's flowers_1 example in the pinned Isaac 6 converter environment."""
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom
from usd_convert_gsplat import read_ply, write_gaussian_splat_usd


def main(path):
    source = path/'flowers_1/flowers_1.ply'
    data = read_ply(str(source))
    write_gaussian_splat_usd(data, str(path/'gaussian_visual.usdc'), source_file=str(source),
                             prim_name='Flowers', up_axis='Y')
    stage = Usd.Stage.CreateNew(str(path/'tum_gaussian_patrol.usda'))
    # The regression harness uses these prim paths for both its sample and its geometry control.
    stage.DefinePrim('/World/Visual/PhaseIXGaussian').GetReferences().AddReference('./gaussian_visual.usdc', '/Flowers')
    box = UsdGeom.Cube.Define(stage, '/World/RealRoom/Surface')
    cloud = np.asarray(data.positions)
    lo, hi = np.quantile(cloud, [.05,.95], axis=0)
    center = (hi+lo)/2
    radius = np.linalg.norm(hi-lo)/2
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.CreateSizeAttr(float(radius*.5))
    box.MakeInvisible()
    stage.GetRootLayer().Save()
    for i, direction in enumerate([[0,-.25,-1],[1,-.2,0],[0,-.15,1]]):
        offset = np.array(direction, dtype=float)
        forward = -offset/np.linalg.norm(offset)
        right = np.cross(forward,[0,1,0])
        right /= np.linalg.norm(right)
        down = np.cross(forward,right)
        pose = np.eye(4)
        pose[:3,:3] = np.column_stack([right,down,forward])
        pose[:3,3] = center - forward * radius * 2.4
        (path/f'camera_{i}.json').write_text(json.dumps(dict(survey_frame=f'official_flowers_{i}',
            pose_camera_to_world_optical=pose.tolist(), focal_mm_at_36mm_aperture=25,
            point_count=len(cloud), robust_center=center.tolist(), robust_radius=float(radius)),indent=2))
    print('Official sample splats:',len(cloud), 'SH rest:',data.f_rest.shape, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
