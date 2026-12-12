"""Replace colors in the frozen projective atlas with the full PLY at its source views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from recon.io.ply import read_ply
from recon.gaussian.render import render
from scripts.phase9.visual.input_data import digest


def bake(model, layout, survey, output, surface_cloud=None):
    data = read_ply(model)
    def fields(names):
        return np.column_stack([data[k] for k in names])
    host = dict(means=fields('xyz'), scales=fields([f'scale_{i}' for i in range(3)]),
                quats=fields([f'rot_{i}' for i in range(4)]), opacities=data['opacity'].copy(),
                sh0=fields([f'f_dc_{i}' for i in range(3)])[:, None, :],
                shN=fields([f'f_rest_{i}' for i in range(45)]).reshape(-1,3,15).transpose(0,2,1).copy())
    splats = {k:torch.from_numpy(v).cuda() for k,v in host.items()}
    with np.load(survey) as cameras:
        K = cameras['K'].astype('f4')
        poses = cameras['rgb_c2w'].astype('f4')
        training = set(cameras['train'].tolist())
    native_K = K.copy()
    K[:2,2] += .5
    intrinsics = torch.from_numpy(K[None]).cuda()
    atlas = cv2.imread(str(layout/'rgb.png'))
    rec = json.loads((layout/'layout.json').read_text())
    counts = []
    samples = []
    from . import cloud
    with torch.inference_mode():
        for item in rec['selected']:
            frame, slot = item['frame'], item['slot']
            if frame not in training:
                raise ValueError('Atlas used a non-training view')
            c2w = torch.from_numpy(poses[frame,None]).cuda()
            rgbd, alpha, _ = render(splats, c2w, intrinsics, 640, 480, degree=3, depth=True)
            pixels = rgbd[0, ..., :3].clamp(0,1).mul(255).round().byte().cpu().numpy()[:,:,::-1]
            if surface_cloud is not None:
                samples.append(cloud.samples(rgbd[0].cpu().numpy(), alpha[0,...,0].cpu().numpy(), poses[frame], native_K))
            if slot < 30:
                left, top, w, h = (slot%6)*644, (slot//6)*484, 640, 480
            else:
                j = slot-30
                left, top, w, h = (j%12)*324, 2420+(j//12)*244, 320, 240
            pixels = cv2.resize(pixels,(w,h), interpolation=cv2.INTER_AREA)
            atlas[top:top+h+4,left:left+w+4] = cv2.copyMakeBorder(pixels,2,2,2,2,cv2.BORDER_REPLICATE)
            counts.append(dict(frame=frame, low_alpha_pixels=int((alpha < .6).sum()),total=640*480))
    if surface_cloud is not None:
        cloud.fuse(samples, surface_cloud, [r['frame'] for r in counts], model)
    if not cv2.imwrite(str(output), atlas):
        raise IOError(output)
    output.with_suffix('.json').write_text(json.dumps(dict(model=str(model.resolve()),model_sha256=digest(model),
        count=len(data), layout_sha256=rec['layout_sha256'], mode='classic SH3 expected/color, alpha <.6 counted; RGB unchanged',
        atlas_sha256=digest(output), sources=counts),indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('ply','layout','survey','output'):
        p.add_argument(n,type=Path)
    p.add_argument('--surface-cloud', type=Path)
    a=p.parse_args()
    bake(a.ply,a.layout,a.survey,a.output,a.surface_cloud)
