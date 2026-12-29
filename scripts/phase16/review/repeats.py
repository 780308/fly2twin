"""Verify actual reruns in isolated directories and postscore ICL M90 regression."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from .common import A, EVIDENCE, K, LIST, OLD, Q, R, SCENE, fingerprint, publish, read, rgb, rows, sha, z
from .cross import digest
from .estimator import verify_fit, verify_z
from .permissions import anonymous
from .series import ICL, evaluate, ranking, records


def verify_sparse(path,query,local,cameras,bank,ranks,extra_ranks=None):
    idx=read(path/'match/index.json')
    with np.load(path/'match/matches.npz',allow_pickle=False) as archive:
        pp,counts,chosen=[archive[k] for k in ('points','counts','slots')]
    b=read(path/'solve/pairs.json')
    queries=idx['q']
    gs=idx['g']
    lists=(ranks,extra_ranks) if extra_ranks is not None else (ranks,)
    for orders in lists:
        assert set(orders)==set(ranks) and all(len(v)>=5 and len(set(v[:5]))==5 for v in orders.values())
    names=[(q,g) for q in sorted(ranks) for g in dict.fromkeys(ranks[q][:5]+(extra_ranks[q][:5] if extra_ranks else []))]
    assert len(b)==len(names)==len(set(names))
    assert len(idx['pairs'])==len(chosen)==len(counts)==len(names)
    pairs=np.asarray([(queries.index(q),gs.index(g)) for q,g in names])
    perm=np.asarray(idx['order'])
    assert sorted(perm.tolist())==list(range(len(names))) and np.array_equal(pairs[perm],idx['opaque'])
    matchsha=anonymous(path/'match/pixels',(np.stack([rgb(query,q) for q in queries]),
                       np.stack([rgb(local,g) for g in gs]),pairs[perm]))
    depths=np.stack([z(local,g) for g in gs])
    poses=np.stack([cameras[g]['c2w'] for g in gs])
    solve_sha=anonymous(path/'solve/pnp',(pp,counts,chosen,K,poses,depths))
    start=0
    for key,size,slot,cand in zip(names,counts,chosen,b,strict=True):
        q,g=key
        assert g==gs[slot] and key==(cand['q'],cand['g'])
        assert cand['q_sha']==sha(query/'rgb'/(q+'.png')) and cand['g_sha']==sha(local/'rgb'/(g+'.png'))
        assert cand['z_sha']==sha(local/'z'/(g+'.npy')) and cand['pose_sha']==fingerprint(cameras[g]['c2w'])
        pts=pp[start:start+size]
        start+=size
        assert digest(pts)==cand['points_sha']
        verify_z(pts,depths[slot],cand)
        verify_fit(pts,depths[slot],poses[slot],cand)
        if bank is not None:
            other=bank[key]
            for name,v in cand.items():
                if name not in ('match_s','filter_s','pnp_s'):
                    assert v==other[name],(key,name)
    return dict(n=len(names),match_input_sha=matchsha,pnp_input_sha=solve_sha)


def analyze(scene,run):
    score_op=R/'operations'/(run+'_score')
    if (score_op/'exit').read_text().strip()!='0':
        raise ValueError(f'Incomplete scoring {run}')
    root=R/scene/run
    launched=read(root.parent/(run+'.launch.json'))
    assert launched['exit']==0 and sha(root/'opens')==launched['trace']
    assert sha(root/'blind.json')==launched['blind']
    if scene=='room':
        query=Q
        local=A
        camera=LIST/'gallery_low.json'
        truth=rows(LIST/'confirm_low.json')
        model=SCENE
    else:
        query=ICL/'capture/confirm/data'
        lock=read(EVIDENCE/'locks/inputs.json')
        local=Path(lock['icl_A']['root'])
        camera=ICL/'lists/gallery_low.json'
        truth=rows(ICL/'lists/confirm_low.json')
        model=ICL/'package/dev/A_M90/scene'
    cams=rows(camera)
    mounts={k:Path(v) for k,v in launched['mounts'].items()}
    assert set(mounts)==set(launched['data'])
    for k,p in mounts.items():
        if k.startswith('/input/query/rgb/'):
            assert p==query/'rgb'/p.name and p.stem in truth
        elif k.startswith('/input/local/'):
            assert p==local/k.removeprefix('/input/local/')
        elif k.startswith('/input/scene/'):
            # Direct ICL caller uses the same scene directory as the observation release.
            if scene=='room':
                assert p==model/p.name
            else:
                assert p.is_relative_to(ICL) and p.parent.name=='scene'
        else:
            assert k=='/input/cameras.json' and p==camera
        assert sha(p)==launched['data'][k]
    assert set(launched['opened'])<=set(mounts)
    assert len([k for k in launched['opened'] if k.startswith('/input/query/rgb/')])==40
    generated=read(root/'gallery/sandbox.json')
    assert not any(k.startswith('/input/query') for k in generated['read'])
    assert sha(root/'gallery/opens')==generated['trace']
    if scene=='room':
        for sub in ['V00','V01','V10','V11','masks']:
            for p in (R/'room/gallery_001'/sub).rglob('*'):
                if p.is_file():
                    assert sha(p)==sha(root/'gallery'/p.relative_to(R/'room/gallery_001'))
        assert all(sha(root/'gallery/V00/rgb'/(k+'.png'))==sha(A/'rgb'/(k+'.png')) for k in cams)
    else:
        assert all(sha(root/'gallery/V00/rgb'/(k+'.png'))==sha(local/'rgb'/(k+'.png')) for k in cams)
        scene_hashes=read(local/'manifest.json')['model']
        assert all(sha(mounts['/input/scene/'+k])==v for k,v in scene_hashes.items())
    res={}
    checked=set()
    for item in sorted((root/'series').glob('*.json')):
        doc=read(item)
        assert not doc['full']
        tag=item.stem
        parts=tag.split('_')
        _,variant,asset,tool=parts
        assert asset=='A' and tool==doc['tool']
        rank=Path(doc['rank'])
        ranked=read(rank/'ranks.json')
        if rank not in checked:
            ranking(rank,query,root/'gallery'/variant,sorted(truth),sorted(cams))
            checked.add(rank)
        bank=None
        if scene=='room':
            previous=R/'room/dev_001'
            oldr=read(previous/'rank'/parts[0]/variant/'ranks.json')
            for k in ('ranking','scores','opaque_g','opaque_q'):
                assert ranked[k]==oldr[k]
            prior=read(previous/'series'/(tag+'.json'))
            bank={(r['q'],r['g']):r for d in prior['solved'] for r in records(Path(d))}
        info=verify_sparse(Path(doc['solved'][0]).parent,query,local,cams,bank,ranked['ranking'])
        result=evaluate(doc,truth,cams)
        assert result['U'] is None
        if scene=='room':
            original=read(previous/'choice'/tag/'winners.json')
            repeated=read(Path(doc['choice'])/'winners.json')
            for q,a in original.items():
                assert all(repeated[q][k]==a[k] for k in ('chosen','g','status','estimate_c2w'))
        res[tag]=dict(result=result,raw=info)
    return res


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene',choices=['room','icl'],required=True)
    options=ap.parse_args()
    cv2.setNumThreads(2)
    names=(['direct00_001','direct11_001','repeat00_001','repeat11_001','repeatNet00_001','repeatNet11_001']
          if options.scene=='room' else ['regAlex00_001','regAlex11_001','regNet00_001','regNet11_001'])
    outcomes={}
    for run in names:
        outcomes[run]=analyze(options.scene,run)
        print(run,[(k,v['result']['C'],v['result']['wrong']) for k,v in outcomes[run].items()],flush=True)
    publish(options.scene+'_replays',dict(runs=outcomes))


if __name__=='__main__':
    main()
