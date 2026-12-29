"""Regenerate the grandfathered geometric weights and feature bins from high scout images only."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scripts.phase15.select_worker import load_scouts, geometry_weights
from scripts.phase15.select_features import sparse_features, surface_points, predicted_visibility


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(13)
    with open('/input/design.json') as stream:
        design=json.load(stream)
    assert set(design)=={'scouts','sites','K','width','height','floor_z'}
    scouts,_=load_scouts(design,Path('/input/pilot'))
    ids={r['id'] for r in design['scouts']}
    candidates=sorted((r for r in design['sites'] if r['high']['id'] not in ids),key=lambda r:r['site'])
    assert len(candidates)==290
    camera=np.array(design['K'])
    poses=[np.array(c['low']['c2w']) for c in candidates]
    points,*_=sparse_features(scouts,camera)
    surface=surface_points(scouts,camera)
    _,bins=predicted_visibility(points,surface,poses,camera,640,480)
    geometry,_=geometry_weights(scouts,poses,camera,640,480,design['floor_z'])
    for data in (np.asarray([r['site'] for r in candidates]),geometry,bins):
        np.save(sys.stdout.buffer,data,allow_pickle=False)


if __name__=='__main__':
    main()
