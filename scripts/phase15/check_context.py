"""Describe available common scene context at the already-audited views. No localization."""
from pathlib import Path
import json

import cv2
import numpy as np

from .check_sensor import OBS, CAPTURE, K, RAYS, archive, role, ints


def main(directory):
    input_path = directory / 'sensor_review.json'
    main = json.loads(input_path.read_text())
    wq, wg = CAPTURE / 'confirm', CAPTURE / 'gallery_low'
    aq, ag = OBS / 'confirm', OBS / 'gallery'
    q = role('confirm', wq, aq)
    g = role('gallery_low', wg, ag)
    sl = np.s_[4:480:4, 4:640:4]
    comparisons = {}
    context = {}
    for qkey, ids in main['sample_origins'].items():
        qp, (qz, qaz), (query, _) = archive(wq, aq, q, qkey, True)
        qpose = np.asarray(qp['c2w'])
        d = qz[sl]
        valid = d > 0
        p = ((d[..., None] * RAYS[sl]) @ qpose[:3, :3].T + qpose[:3, 3])[valid]
        gray = cv2.cvtColor(query, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Central differences inside the W-valid mask; this describes lost context, not detector quality.
        energy = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        nonfloor = (qpose[2, 3] - (np.arange(480)[:, None] - K[1, 2]) / K[1, 1] * qz) >= .3
        miss = (qz > 0) & (qaz <= 0)
        context[qkey] = dict(pixels=ints(qz > 0), gradient_energy_valid=float(energy[qz > 0].sum()),
                             gradient_energy_missing=float(energy[miss].sum()), missing=ints(miss),
                             nonfloor=ints((qz > 0) & nonfloor), nonfloor_missing=ints(miss & nonfloor))
        comparisons[qkey] = []
        for label in ('nearest_geometrically_admissible','sealed_M90_rank_one'):
            gkey = ids[label]
            gp, (gz, gaz), _ = archive(wg, ag, g, gkey)
            pose = np.asarray(gp['c2w'])
            xyz = (p - pose[:3, 3]) @ pose[:3, :3]
            front = xyz[:, 2] > .05
            uv = xyz[front, :2] / xyz[front, 2, None] * 420. + K[:2, 2]
            u, v = np.rint(uv).astype(int).T
            inside = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
            x, y = u[inside], v[inside]
            ww = gz[y,x]; aa = gaz[y,x]; target = xyz[front, 2][inside]
            both = (ww > 0) & (abs(ww - target) <= .05)
            same = both & (aa > 0) & (abs(aa - target) <= .05)
            comparisons[qkey].append(dict(role=label, gallery=gkey, sampled_world_query=ints(valid),
                  projected_in_gallery=ints(inside), world_world_visible=ints(both), world_asset_visible=ints(same),
                  in_world_but_asset_missing=ints(both & (aa <= 0)),
                  in_world_beyond_asset_far_clip=ints(both & (target > 10)),
                  same_gallery_missing=ints((gz > 0)&(gaz <= 0)),
                  camera_center_distance_m=float(np.linalg.norm(qpose[:3, 3] - pose[:3, 3])),
                  yaw_distance_deg=abs((qp['yaw_deg'] - gp['yaw_deg'] + 180) % 360 - 180)))
    (directory / 'context_probe.json').write_text(json.dumps(dict(comparisons=comparisons, context=context), indent=2) + '\n')
    print(json.dumps(dict(comparisons=comparisons, context=context)))

if __name__ == '__main__':
    cv2.setNumThreads(1)
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    if (args.directory / 'context_probe.json').exists():
        raise FileExistsError(args.directory / 'context_probe.json')
    main(args.directory)
