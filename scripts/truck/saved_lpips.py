"""Score saved fixed-view images with the verified AlexNet LPIPS backbone."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.io.common import dump,digest


@torch.inference_mode()
def evaluate(run):
    identity=json.loads((run/'train/identity.json').read_text());prep=Path(identity['prepared'])
    frames={r['frame_id']:r for r in json.loads((prep/'manifest.json').read_text())['frames']}
    model=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).cuda().eval()
    def tensor(img):
        return torch.from_numpy(np.ascontiguousarray(img[...,::-1])).permute(2,0,1)[None].cuda().float()/255
    for folder in sorted((run/'evaluation').iterdir()):
        meta=folder/'summary.json'
        if not meta.is_file(): continue
        w,h=json.loads(meta.read_text())['resolution']
        rows=[]
        for fid in identity['dev_ids']:
            frame=frames[fid]
            if frame.get('mask'): raise ValueError('Masked LPIPS requires a separate registered perceptual protocol')
            gt=cv2.resize(cv2.imread(str(prep/frame['path'])),(w,h),interpolation=cv2.INTER_AREA)
            rec=cv2.imread(str(folder/f'{fid}.png'))
            if rec is None or rec.shape!=gt.shape:raise ValueError('Missing or mismatched fixed view')
            result=float(model(tensor(rec),tensor(gt)));model.reset()
            rows.append(dict(frame_id=fid,lpips_alex=result))
        with (folder/'lpips.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        vals=[r['lpips_alex'] for r in rows]
        dump(folder/'lpips.json',dict(count=len(vals),mean=float(np.mean(vals)),median=float(np.median(vals)),method='AlexNet LPIPS torchmetrics 1.7.4, RGB [0,1], saved 8-bit render vs resized original',resolution=[w,h],source_sha256=digest(Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='+')
    for r in p.parse_args().runs: evaluate(r)
