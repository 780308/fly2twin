"""Compare native visible/hidden fields to co-located classic PLY renders."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def compare(on, off, reference):
    im, hidden = [cv2.imread(str(p)).astype('f4')/255 for p in (on,off)]
    truth=cv2.resize(reference,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_AREA)
    active=np.max(np.abs(im-hidden),axis=-1)>12/255
    result=dict(changed_pixels=int(active.sum()),pixels=int(active.size),
                on_psnr_db=float(-10*np.log10(max(1e-12,np.square(im-truth).mean()))),
                off_psnr_db=float(-10*np.log10(max(1e-12,np.square(hidden-truth).mean()))))
    if active.sum()>10:
        result['changed_rgb_correlation']=float(np.corrcoef(im[active].ravel(),truth[active].ravel())[0,1])
    return result


def main(run, probe, full):
    if full:
        summary={}
        for n in (29,70,78):
            prefix=f'extra_{n:03d}'
            with np.load(full/'extra'/f'{n:03d}.npz') as data:
                ref=data['rgb'][:,:,::-1].astype('f4')
            summary[prefix]=compare(probe/(prefix+'_on.png'),probe/(prefix+'_off.png'),ref)
    else:
        ref=cv2.imread(str(run/'decisions/official/camera_0_reference.png')).astype('f4')/255
        summary=compare(probe/'gaussian_visible.png',probe/'gaussian_hidden.png',ref)
    (probe/'reference_comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('probe',type=Path)
    p.add_argument('--full',type=Path)
    a=p.parse_args()
    main(a.run,a.probe,a.full)
