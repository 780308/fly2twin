"""Read historical bytes and camera receipts. Never score estimates here."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from scripts.phase12.runtime import REPO, fingerprint, read, sha, write

REF = REPO/'study/phase14'
K = [[420,0,319.5],[0,420,239.5],[0,0,1]]


def old(table, split, asset):
    with (REF/'evidence/tables'/f'{table}.csv').open() as f:
        return [r for r in csv.DictReader(f)
                if (r['run'],r['split'],r['asset']) == ('main_001',split,asset)]


def historical(run, out):
    inventory, files = {}, {}
    paths = sorted((REF/'lists').glob('*.json'))
    for name in paths:
        if name.name != 'lock.json':
            assert sha(name) == sha(run/'lists'/name.name), name
    lock = {str(p.relative_to(REF)):sha(p) for p in paths +
            [REF/'evidence/tables'/f'{a}.csv' for a in ('ranks','pnp','attempts','gallery','frames')]}
    for asset in ('world','A_H','A_M36','A_M90','C_M90','dev','confirm'):
        is_ref = asset in ('world','dev','confirm')
        name = {'world':'gallery_low','dev':'dev','confirm':'confirm'}.get(asset,'gallery_low')
        stage = 'capture/'+name if is_ref else 'observe/dev/'+asset
        sub = 'data' if is_ref else 'gallery'
        folder = run/stage/sub
        plan = REF/'lists'/(name+'.json')
        state = read(run/'_state'/(stage+'.json'))
        m = read(folder/'manifest.json')
        assert state['status']=='complete' and sha(folder/'manifest.json')==state['files'][sub+'/manifest.json']
        assert m.get('input_sha256',m.get('requests_sha256'))==sha(plan)
        if is_ref:
            assert m['K']==K and m['status']=='PASS' and m['depth_scale']==5000
        else:
            assert m['asset']==asset and m['errors']==0
        rows = read(plan)['frames']
        empty = []
        for r,f in zip(rows,m['frames'],strict=True):
            key = f['id']
            assert r['id']==key and r['K']==K and [r['width'],r['height']]==[640,480]
            pose = np.array(r['c2w'])
            assert abs(np.linalg.det(pose[:3,:3])-1)<1.e-8 and pose[2,3]==r['height_m']
            if is_ref:
                assert all(f[k]==r[k] for k in ('c2w','K','width','height','id'))
            for data,ext in (('rgb','.png'),('z','.npy')):
                if asset=='C_M90' and data=='z':  # Optional appearance-only comparison.
                    continue
                path = folder/data/(key+ext)
                digest = sha(path)
                assert digest == (f['sha256'][data] if is_ref else f[data+'_sha256']) == state['files'][str(path.relative_to(run/stage))]
                files[str(path.relative_to(run))] = digest
                if data=='rgb':
                    with Image.open(path) as im:
                        assert im.size==(640,480) and im.mode=='RGB' and im.format=='PNG'
                        if not im.getbbox():
                            empty.append(key)
                else:
                    z=np.load(path, allow_pickle=False)
                    assert z.shape==(480,640) and z.dtype==np.float32
                    assert (np.isfinite(z)&(z>0)).sum() == f['reference_valid' if is_ref else 'valid']
        inventory[asset] = dict(stage=stage, manifest=sha(folder/'manifest.json'), requests=sha(plan),
                                product=state['product'], n=len(rows),empty=empty)
        if name=='gallery_low':
            for split in ('dev','confirm'):
                source=old('gallery',split,asset)
                assert len(source)==96
                for r in source:
                    assert files[f"{stage}/{sub}/rgb/{r['id']}.png"]==r['sha256']
    pairs = {}
    for split in ('dev','confirm'):
        rows = old('ranks',split,'A_M90')
        pairs[split]=[]
        for r in rows:
            assert files[f"capture/{split}/data/rgb/{r['id']}.png"] == r['query_sha256']
            pairs[split].extend([r['id'],j,g] for j,g in enumerate(r['ranking'].split()[:5],1))
        assert len(pairs[split]) == len(set(map(tuple,pairs[split]))) == 200
    write(out/'files.json',files)
    write(out/'frozen_pairs.json',pairs)
    write(out/'inventory.json',dict(files_fingerprint=fingerprint(files),n=len(files),historical=lock,
                                    sources=inventory, fixed={k:fingerprint(v) for k,v in pairs.items()}))
    print(len(files),fingerprint(files),{k:v['empty'] for k,v in inventory.items()},pairs['confirm'][0])


if __name__=='__main__':
    historical(*(Path(x).resolve() for x in sys.argv[1:]))
