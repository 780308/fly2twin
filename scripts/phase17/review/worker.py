"""Entry points for disjoint isolated PnP and visual-only independent workers."""
import sys
from pathlib import Path
import cv2
import numpy as np
from .commons import read, save


def fit():
    from .fit import estimate
    for path in sorted(Path('/input').glob('case*.npz')):
        obs = {}
        rows = []
        with np.load(path, allow_pickle=False) as data:
            chunks = np.split(data['points'], data['counts'].cumsum()[:-1])
            tool = 'X' if data['tool'] else 'SIFT'
            for i, (chunk, depth, camera) in enumerate(zip(chunks, data['z'], data['poses'], strict=True)):
                row, uv, _ = estimate(chunk, depth, camera, tool)
                row.update(rank=i+1)
                rows.append(row)
                for name, coordinates in uv.items():
                    obs[str(i+1)+'_'+name] = coordinates
        np.savez(Path('/output')/path.name, **obs)
        save(Path('/output')/(path.stem+'.json'), rows)


def visual():
    from .render import Renderer
    from .visual import b0, decide, describe, field
    renderer = Renderer('/input/scene', '/code/reviewer.so')
    for case in sorted(Path('/input').glob('case*.json')):
        root = case.with_suffix('')
        poses = read(case)
        rgb = cv2.imread(str(root.with_suffix('.png')))[:, :, ::-1]
        qdesc, texture = describe(rgb)
        rows, fields, rendering = [], [], {}
        with np.load(root.with_suffix('.npz'), allow_pickle=False) as supports:
            for pose in poses:
                if pose['status'] != 'SOLVED':
                    continue
                rendered, depth, meta = renderer.render(pose['estimate_c2w'])
                key = str(pose['rank'])
                uv = {name: supports[key+'_'+name] for name in ['valid', 'initial', 'final']}
                rows.append(pose)
                fields.append(field(qdesc, texture, rendered, depth, uv))
                rendering[key] = meta
        result = decide(rows, fields)
        original = result['B0']
        if original:
            i = next(i for i, r in enumerate(rows) if r['rank'] == original)
            winner_only = decide([rows[i]], [fields[i]])
        else:
            winner_only = decide([], [])
        reverse = decide(rows[::-1], fields[::-1])
        assert reverse['B0'] == original
        assert all(reverse['scores'][v]['rank'] == result['scores'][v]['rank'] for v in result['scores'])
        save(Path('/output')/case.name, dict(A=result, B=winner_only, render=rendering))
        print(case.name, len(rows), flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    {'fit': fit, 'visual': visual}[sys.argv[1]]()
