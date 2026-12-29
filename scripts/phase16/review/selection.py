"""Review station choices and fixed-budget reruns, including original inputs, fits and depth quality."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
from .common import EVIDENCE, OLD, R, REPO, fingerprint, publish, read, rows, sha, z
from .estimator import verify_z
from .series import ICL, evaluate, ranking

SEL=EVIDENCE/'selection'
ARCH=REPO/'study/phase15/evidence'
SRC=ICL/'capture/build/data'
Q=ICL/'capture/dev/data'


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def choices():
    meta=read(ARCH/'tables/selector_input.json')
    src={r['site']:r for r in meta['sites']}
    scout_ids=[v['id'] for v in meta['scouts']]
    scouts={v.split('_')[0] for v in scout_ids}
    pool=set(src)-scouts
    method=read(ARCH/'selection/icl/selected_sites.json')
    base=set(method['T36'])
    pred={v['site']:int(v['visible']) for v in table(ARCH/'selection/icl/predictions.csv')}
    yaw=lambda k: int(round(np.degrees(np.arctan2(src[k]['low']['c2w'][1][2],src[k]['low']['c2w'][0][2]))))%360
    bad={k for k in pool if yaw(k) in (180,225,270)}
    zeros={k for k,v in pred.items() if not v}
    assert len(pool)==290 and len(zeros)==111 and zeros.isdisjoint(base) and len(bad)==107 and len(bad&zeros)==106
    lost={'b332','b334','b342'}
    direct={'b329','b335','b347'}
    angle={'b329','b334','b346'}
    assert all(yaw(k)==225 for k in direct)
    assert sorted(tuple(src[k]['low']['base_xy_m']) for k in direct)==sorted(tuple(src[k]['low']['base_xy_m']) for k in angle)
    full=read(SEL/'selected_sites.json')
    test={'T36':base,'T36_directed':(base-lost)|direct,'T36_direction':(base-lost)|angle}
    for seed in (13,37,73):
        rng=np.random.Generator(np.random.PCG64(seed))
        test[f'T36_random_{seed}']=(base-lost)|set(rng.choice(sorted(pool-base-direct),3,replace=False))
    assert {k:set(v) for k,v in full.items()}==test
    return dict(scanned=290,zero=111,zero_selected=0,opposed_count=107,opposed_zero=106),src,scout_ids


def quota(src,scout_ids):
    bound=R/'icl/select_quota36_001'
    shadow=bound/'only_scout_observations'
    expected={f'{role}/{k}.png' for role in ('rgb','depth') for k in scout_ids}
    assert {str(p.relative_to(shadow)) for p in shadow.rglob('*') if p.is_file()}==expected
    a,b=[bound/'choose'/k for k in ('primary','hidden_absent')]
    assert {p.name:sha(p) for p in a.iterdir()}=={p.name:sha(p) for p in b.iterdir()}
    accesses=list(bound.glob('_attempts/*/choose/*/reads.json'))
    assert len(accesses)==2
    for p in accesses:
        opened={Path(f) for f in read(p)}
        observation=shadow if p.parent.name=='hidden_absent' else SRC
        assert {str(f.relative_to(observation)) for f in opened if f.suffix=='.png'}==expected
    strata={k:v['stratum'] for k,v in src.items()}
    meta=read(ARCH/'tables/selector_input.json')
    target=Counter(strata[k] for k in meta['fixed_m36_sites'])
    pool=set(src)-{v.split('_')[0] for v in scout_ids}
    picks={}
    for g in ('GQ36','TQ36','TQ36_task_off'):
        steps=read(a/('steps_'+g+'.json'))
        bystep=defaultdict(list)
        for row in table(a/('scores_'+g+'.csv')):
            bystep[int(row['step'])].append(row)
        available=pool.copy()
        left=target.copy()
        chosen=[]
        for i,s in enumerate(steps,1):
            active={k for k in available if left[strata[k]]>0}
            rr=bystep[i]
            assert {row['site'] for row in rr}==active and len(rr)==len(active)
            d={row['site']:float(row['geometry_gain']) for row in rr}
            t={row['site']:float(row['task_gain']) for row in rr}
            maxg=max(d.values())
            guard={k for k in active if d[k]>=.95*maxg}
            if g!='TQ36' or maxg<=0 or len({t[k] for k in guard})<2:
                k=min(active,key=lambda k:(-d[k],k))
            else:
                k=min(guard,key=lambda k:(-t[k],-d[k],k))
            assert s['site']==k
            available.remove(k)
            chosen.append(k)
            left[strata[k]]-=1
        assert sum(left.values())==0 and len(chosen)==36
        picks[g]=chosen
    assert picks['GQ36']==picks['TQ36_task_off']
    return dict(scout_read_files=len(expected),exact_replay_outputs=len(list(a.iterdir())),
                rounds=108,changed_each_side=len(set(picks['GQ36'])-set(picks['TQ36'])))


def verify_group(g,build,truth,cameras,run="localize_001",budget=36):
    src=rows(SRC/'manifest.json')
    input_folder=build/'inputs'/g
    roster=rows(input_folder/'manifest.json')
    assert len(roster)==len({r['site'] for r in roster.values()})==362 and sum(k.endswith('h018') for k in roster)==budget
    digest=read(EVIDENCE/'locks/inputs.json')['icl_build']['sha256']
    for k,r in roster.items():
        assert r['c2w']==src[k]['c2w']
        for role in ('rgb','depth'):
            p=r[role]
            assert digest[p]==sha(input_folder/p)==sha(SRC/p)
    local=build/'observe'/g/'gallery'
    tag=read(local/'manifest.json')
    scene=build/'package'/g/'scene'
    assert tag['requests_sha256']==sha(ICL/'lists/gallery_low.json')
    assert all(sha(scene/k)==v for k,v in tag['model'].items())
    diagnostics=build/('diagnostic' if (build/'diagnostic').exists() else 'observe')/g/'dev'
    checks={r['id']:r for r in table(build/'quality'/g/'frames.csv')}
    q20=defaultdict(list)
    for name,frame in rows(diagnostics/'manifest.json').items():
        depth=z(diagnostics,name)
        original=z(Q,name)
        valid=np.isfinite(original) & (original>0)
        valid_rec=np.isfinite(depth) & (depth>0)
        both=valid & valid_rec
        err=abs(original[both].astype(float)-depth[both])
        original_n=int(valid.sum())
        items={'reference':original_n,'good':int((err<=.2).sum()),'good05':int((err<=.05).sum()),
               'missing':int((valid & ~valid_rec).sum()),'paired':int(both.sum())}
        assert all(int(checks[name][k])==v for k,v in items.items())
        q20[name.rsplit('_',1)[1]].append(items['good']/original_n)
    root=R/'icl'/run
    ranking(root/g/'rank',Q,local,sorted(truth),sorted(cameras))
    solutions=root/g/'X'
    idx=read(solutions/'match/index.json')
    with np.load(solutions/'match/matches.npz',allow_pickle=False) as f:
        pp,n,slots=f['points'],f['counts'],f['slots']
    depths={k:z(local,k) for k in idx['g']}
    fits=read(solutions/'solve/pairs.json')
    start=0
    for r,size,slot in zip(fits,n,slots,strict=True):
        gid=idx['g'][slot]
        assert gid==r['g'] and r['depth_id']==r['local_rgb']==g and tag['asset']=='A_'+g
        assert sha(local/'z'/(gid+'.npy'))==r['z_sha'] and sha(local/'rgb'/(gid+'.png'))==r['g_sha']
        assert r['pose_sha']==fingerprint(cameras[gid]['c2w'])
        verify_z(pp[start:start+size],depths[gid],r)
        start+=size
    assert start==len(pp)
    results={}
    for kind in ('own','fixed'):
        doc=read(root/'series'/(g+'_'+kind+'.json'))
        assert not doc['full'] and doc['asset']==g and doc['tool']=='X'
        if kind=='fixed':
            assert Path(doc['rank'])==OLD.parent/'icl/acquisition_001/dev/fixed.json'
        summ=evaluate(doc,truth,cameras)
        assert summ['U'] is None
        results[kind]=summ
    return dict(**results,low_q20=float(np.mean(q20['h018'])),high_q20=float(np.mean(q20['h140'])),
                input_images=len(roster),quality_frames=len(checks),depth_indices=len(fits))


def main():
    observed,src,scout_ids=choices()
    quotas=quota(src,scout_ids)
    truth=rows(ICL/'lists/dev_low.json')
    cams=rows(ICL/'lists/gallery_low.json')
    sealed=read(SEL/'groups.json')|read(SEL/'groups_quota36.json')
    results={}
    for g in [*sealed,'M36','G36','R36_13','R36_37','R36_73']:
        if g in ('GQ36','TQ36'):
            root=R/'icl/build_quota36_001'
        elif g in sealed:
            root=R/'icl/build_001'
        else:
            root=OLD.parent/'icl/build_001'
        if g in sealed:
            group=sealed[g]
            assert set(group)==set(rows(root/'inputs'/g/'manifest.json')) and set(scout_ids)<=set(group)
        results[g]=verify_group(g,root,truth,cams)
        print(g,results[g]['own']['C'],results[g]['own']['wrong'],flush=True)
    publish('icl36',dict(original_choice_bias=observed,quota=quotas,groups=results))


if __name__=='__main__':
    main()
