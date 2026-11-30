"""Record an image-derived display vertical without rotating the trained SH basis."""
import argparse
import json
from pathlib import Path

import numpy as np

from recon.io.common import dump


def update(directory):
    for path in [directory/'scene.json',directory/'scene-web.json']:
        if not path.exists(): continue
        scene=json.loads(path.read_text());rail=scene['capture_corridor']
        active=np.isin(rail['frame_ids'],rail['training_frame_ids'])
        up_per_camera=-np.array(rail['rotations_c2w'])[active,:,1]
        up=np.median(up_per_camera,axis=0)
        if np.linalg.norm(up)<.4: raise ValueError('Ambiguous display vertical from training cameras')
        up/=np.linalg.norm(up)
        agreement=np.degrees(np.arccos(np.clip(up_per_camera@up,-1,1)))
        scene['world_up']=up.tolist()
        scene['coordinate_system']='right-handed SfM working frame; optical axes right/down/forward; c2w maps camera to world'
        scene['coordinates'].update(world_up=up.tolist(),gravity_alignment='Display vertical estimated as normalized componentwise median of training-camera up axes; gravity unmeasured.',
                                    camera_up_median_deviation_deg=float(np.median(agreement)))
        norm=scene['world_from_normalized']
        norm['work_units_per_normalized_unit']=norm['meters_per_unit']
        norm['translation_work_units']=norm['center']
        norm['units']='arbitrary SfM working units; the legacy meters_per_unit field stores working units per normalized unit'
        dump(path,scene)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('export',type=Path)
    update(p.parse_args().export)
