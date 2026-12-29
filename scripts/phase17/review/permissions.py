"""Validate actual successful opens, numeric payloads and the exported query/support mapping."""
import argparse
from pathlib import Path
import re
import cv2
import numpy as np
from .commons import K, read, save, sha
from .crosscheck import get_fits
from .source import E, REPO, R17, old_batch


def accesses(worker, inputs):
    log=read(worker/'reads.json')
    assert log['trace_sha256']==sha(worker/'open.trace')
    allowed={k:sha(v) for k,v in inputs.items()}
    assert {k:v['sha256'] for k,v in log['data_read_only'].items()}==allowed
    observed=set()
    for line in (worker/'open.trace').read_text(errors='replace').splitlines():
        m=re.search(r'= \d+<(/[^>]+)>$',line)
        if m:
            name=m[1]
            if name.startswith('/input/') and 'O_DIRECTORY' not in line:
                observed.add(name)
            assert not re.search(r'/(scored|truth|old_eval_001|old_blind_001|study)/',name), name
    assert observed==set(inputs),(observed,set(inputs))
    assert not any('evaluate.py' in k or k.endswith('/development.py') for k in log['opened_code_sha256'])
    return dict(trace_sha=log['trace_sha256'],seen=sorted(observed))


def inspect(source, visual, config):
    pool=read(source/'mapping.json')
    order=pool['order']
    assert len(set(map(tuple,order)))==len(order)
    manifest=read(config['gallery']/'manifest.json')
    hash_scene=manifest['model']
    cams={r['id']:r for r in read(config['camera'])['frames']}
    pnp=accesses(source/'pnp',{'/input/arrays.npz':source/'arrays.npz'})
    with np.load(source/'arrays.npz',allow_pickle=False) as arr:
        assert set(arr.files)=={'points','counts','slots','K','poses','z','halves'}
        assert np.array_equal(K,arr['K'])
        ids=pool['gs']
        refs=arr['poses']
        depth=arr['z']
        for g,pose,z in zip(ids,refs,depth,strict=True):
            assert np.array_equal(cams[g]['c2w'],pose)
            assert np.array_equal(np.load(config['gallery']/'z'/(g+'.npy'),allow_pickle=False),z)
        assert [ids[j] for j in arr['slots']]==[g for _,q,g in order]
        assert arr['points'].shape==(sum(arr['counts']),5)
    assert read(visual/'receipt.json')['input']==sha(source/'receipt.json')
    static={'/input/arrays.npz':visual/'arrays.npz','/input/scene/scene.usda':REPO/'scripts/phase17/visual.usda'}
    for nm in ('survey_visual.usdc','appearance.png'):
        actual=config['scene']/nm
        assert sha(actual)==hash_scene[nm]
        static['/input/scene/'+nm]=actual
    if not (visual/'arrays.npz').exists():
        assert read(visual/'empty.json')['reason']=='NO_ELIGIBLE_POSE'
        return dict(pnp=pnp,empty=True)
    layout=read(visual/'join.json')
    support=get_fits(source/'pnp/support.jsonl.gz')
    n=0
    rows=layout['names']
    assert len(set(rows))==len(rows)
    with np.load(visual/'arrays.npz',allow_pickle=False) as arr:
        assert set(arr.files)=={'rgb','K','indices','poses','uv','is_fit','offsets','groups','half','save','external'}
        assert np.array_equal(arr['K'],K)
        if arr['external']:
            for k in ('libphase17_vlfeat.so','src/vlfeat/bin/glnxa64/libvl.so'):
                static['/input/'+k]=R17/'components'/k
        for q,rgb in zip(rows,arr['rgb'],strict=True):
            assert np.array_equal(rgb,cv2.imread(str(config['query']/'rgb'/(q+'.png')))[:,:,::-1])
        poses,uv,flags,offsets,sel=[arr[k] for k in ('poses','uv','is_fit','offsets','indices')]
        assert len(poses)==len(layout['renders'])==len(sel) and len(offsets)==len(poses)+1
        assert offsets[0]==0 and offsets[-1]==len(uv)==len(flags)
        assert sorted(j for _,h,j in layout['renders'])==list(range(len(poses)))
        for i,h,j in layout['renders']:
            fit=support[i][h+1]
            assert order[i][1]==rows[sel[j]]
            assert np.array_equal(poses[j],fit['estimate_c2w'])
            ids=set(fit['initial'])|set(fit['final'])
            take=slice(offsets[j],offsets[j+1])
            assert np.array_equal(uv[take],fit['xy'])
            assert np.array_equal(flags[take],[x in ids for x in fit['valid']])
            n+=len(fit['xy'])
    seen=accesses(visual/'blind',static)
    return dict(pnp=pnp, visual=seen, queries=len(rows), pairs=len(order), estimates=len(sel), coordinates=n)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--restore',default='restore_001')
    parser.add_argument('--visual',default='visual_001')
    args=parser.parse_args()
    result={}
    for batch in ('dev','confirm','icl'):
        for group in sorted((R17/args.restore/batch).iterdir()):
            desc,var=(group.name.split('_') if batch=='icl' else ('AlexNet','V11'))
            config=old_batch(batch,desc,var)
            result[batch+'/'+group.name]=inspect(group,R17/args.visual/batch/group.name,config)
    save(E/'review'/(args.run+'.json'),result)
    print({k:(v['queries'],v['estimates']) for k,v in result.items()})

if __name__=='__main__':
    main()
