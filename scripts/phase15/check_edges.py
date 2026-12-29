"""Quantify isolated triangle-boundary differences from float operation ordering."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.phase8.scene.build_room import open_tsdf
from scripts.phase13.mesh import raycast, rays, triangles
from .check_sensor import CAPTURE, OBS, MODEL, K, RAYS, archive, cast, role, ints


def main(directory):
    meta = json.loads((directory / 'sensor_review.json').read_text())
    qq = {'confirm': (CAPTURE/'confirm', OBS/'confirm'), 'gallery_low': (CAPTURE/'gallery_low', OBS/'gallery')}
    rosters = {n:role(n,*pair) for n,pair in qq.items()}
    xyz, _, _, tri = open_tsdf(MODEL/'survey/registered_rgbd_tsdf.ply')
    scene = triangles(xyz, tri)
    totals = Counter()
    for key in meta['sample_rows']:
        name = 'confirm' if key.startswith('confirm') else 'gallery_low'
        row, (_, stored), _ = archive(*qq[name], rosters[name], key)
        pose = np.array(row['c2w'])
        exact, _, _ = cast(scene,pose,.05,RAYS)
        exact = np.where((exact >= .05)&(exact <= 10),exact,0.)
        _, faithful, _ = raycast(scene,pose,rays(640,480,K))
        same = (exact>0)&(stored>0)
        gap=abs(exact-stored)
        maxdepth=cv2.dilate(stored,np.ones((3,3),'u1'))
        mindepth=cv2.erode(stored,np.ones((3,3),'u1'))
        far = same & (gap > .05)
        totals.update(values_compared=stored.size,joint_first_hits=ints(same),
                      formal_arithmetic_differences=ints(faithful!=stored),
                      independent_arithmetic_over5cm=ints(far), independent_arithmetic_over20cm=ints(same&(gap>.20)),
                      over5cm_at_depth_discontinuity_3x3=ints(far&(maxdepth-mindepth>.05)))
    (directory/'edge_probe.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(totals)

if __name__=='__main__':
    cv2.setNumThreads(1)
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    if (args.directory / 'edge_probe.json').exists():
        raise FileExistsError(args.directory / 'edge_probe.json')
    main(args.directory)
