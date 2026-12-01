"""Count nearest-neighbor candidates using the unchanged scale solver on its original inputs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from recon_core.revisit import frame_log_scale_corrections


def measure(base, name, out, prepared):
    shared, revisit = [base/f'{name}-{arm}' for arm in ('shared','revisit')]
    frames=np.load(shared/'cache/frames.npz')
    cameras=np.load(prepared/'cameras.npz')
    assert np.array_equal(frames['frame_ids'],cameras['frame_ids'])
    measured=np.load(revisit/'scales.npz')
    rows=np.searchsorted(frames['frame_ids'],measured['frame_ids'])
    report=json.loads((revisit/'report.json').read_text())
    counts=defaultdict(lambda:[0,0])
    class CountingTree(cKDTree):
        def query(self, x, *args, **kwargs):
            result=super().query(x,*args,**kwargs)
            bucket=counts[kwargs['distance_upper_bound']]
            bucket[0]+=len(x)
            bucket[1]+=np.isfinite(result[0]).sum()
            return result
    cache=shared/'cache'
    with patch('scipy.spatial.cKDTree',CountingTree):
        delta, info=frame_log_scale_corrections(cameras['c2w'][rows],frames['K'][rows],
                    np.load(cache/'depth_m.npy', mmap_mode='r')[rows],np.load(cache/'good.npy', mmap_mode='r')[rows],
                    [f['window'] for f in report['per_frame']],diagnostics=True)
    np.testing.assert_array_equal(measured['revisit_log_scale'],delta)
    assert info==report['revisit']
    with out.open('x') as file:
        writer=csv.writer(file);writer.writerow(['schedule','gate_work','nearest_queries','within_gate','within_gate_and_normal','after_same_matches_median_work'])
        for r in info['rounds']:
            writer.writerow([name,r['gate_m'],*counts[r['gate_m']],r['matches'],r['residual_after_same_matches_median_m']])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','name','out','prepared'): p.add_argument(k,type=str if k=='name' else Path)
    a=p.parse_args()
    measure(a.root,a.name,a.out,a.prepared)
