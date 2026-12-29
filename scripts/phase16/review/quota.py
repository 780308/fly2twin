"""Rebuild both prospective selectors and separate the lexicographic 18-stratum effect."""
from collections import Counter
from collections import defaultdict
import json
import subprocess
from pathlib import Path
import re
from fractions import Fraction

import numpy as np
from .common import EVIDENCE, R, REPO, fingerprint, publish, read, sha
from .selection import ARCH, ICL, SEL, SRC, table


def regenerate(root,design):
    root.mkdir(parents=True,exist_ok=False)
    keys={'scouts','sites','K','width','height','floor_z'}
    metadata=root/'design.json'
    metadata.write_text(json.dumps({k:design[k] for k in sorted(keys)}))
    input_ids={s['id'] for s in design['scouts']}
    assert len(input_ids)==72 and all(k.endswith('_h140') for k in input_ids)
    base=REPO.parent/'s20_work/method_baselines/environments/p1_3dgs'
    cpu=REPO.parent/'s20_work/method_baselines/environments/pgsr_r0'
    cmd=['bwrap','--unshare-all','--new-session','--die-with-parent','--clearenv','--dev','/dev',
         '--proc','/proc','--tmpfs','/tmp','--ro-bind','/usr','/usr','--symlink','usr/bin','/bin',
         '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache']
    mounts={str(base):base,str(cpu):cpu,'/input/design.json':metadata,
            '/code/worker.py':REPO/'scripts/phase16/review/quota_worker.py'}
    for name in ('phase15/select_worker.py','phase15/select_features.py','phase14/guided.py','phase12/runtime.py'):
        mounts['/code/scripts/'+name]=REPO/'scripts'/name
    for s in input_ids:
        for mode in ('rgb','depth'):
            mounts[f'/input/pilot/{mode}/{s}.png']=SRC/mode/(s+'.png')
    for dest,src in mounts.items():
        cmd+=['--ro-bind',str(src),dest]
    trace=root/'opens'
    trace.touch()
    cmd+=['--bind',str(trace),'/tmp/opens','--setenv','HOME','/tmp','--setenv','PATH','/usr/bin:/bin',
          '--setenv','PYTHONPATH','/code','--setenv','OMP_NUM_THREADS','2','--setenv','OPENBLAS_NUM_THREADS','1',
          '--setenv','PYTHONNOUSERSITE','1','--chdir','/code','--','strace','-f','-qq','-z','-yy',
          '-e','trace=open,openat','-o','/tmp/opens',str(cpu/'bin/python'),'-B','/code/worker.py']
    arrays=root/'features.npy'
    with arrays.open('wb') as output:
        subprocess.run(cmd,check=True,stdout=output)
    opened=set(re.findall(r'= \d+<(/input/[^>]+)>',trace.read_text()))
    expected={p for p in mounts if p.startswith('/input/')}
    assert opened==expected
    result=dict(input_files=len(opened),readonly_scout_files=144,
                code={k:sha(v) for k,v in mounts.items() if k.startswith('/code/')},
                raw_weight_sha256=sha(arrays),actual_opens_sha256=sha(trace))
    with arrays.open('rb') as f:
        names,geometry,bins=[np.load(f,allow_pickle=False) for _ in range(3)]
    return names,geometry,bins,result


def hamilton(strata,budget):
    total=sum(strata.values())
    shares={k:Fraction(n*budget,total) for k,n in strata.items()}
    whole={k:v.numerator//v.denominator for k,v in shares.items()}
    order=sorted(shares,key=lambda k:(-(shares[k]-whole[k]),k))
    seats=budget-sum(whole.values())
    for k in order[:seats]:
        whole[k]+=1
    return whole,{k:str(v) for k,v in shares.items()}


def solve(names,g,bins,labels,slots,steps,datum,task,disabled):
    current=set(range(len(names)))
    quota=Counter(slots)
    nh=np.zeros(g.shape[1],int)
    nt=np.zeros(bins.shape[1],int)
    rr=defaultdict(list)
    for row in datum:
        rr[int(row['step'])].append(row)
    picks=[]
    fallback=0
    rows_checked=0
    for i,s in enumerate(steps,1):
        subset=sorted(j for j in current if quota[labels[j]]>0)
        available=Counter(labels[j] for j in current)
        assert all(available[k]>=n for k,n in quota.items())
        geom=(g@(1./(1+nh)))[subset]
        high=max(geom)
        task_gain={}
        for j in subset:
            weights=1./(1+nt)
            valid=bins[j]>=0
            sums=np.bincount(bins[j,valid],weights=weights[valid],minlength=16)
            task_gain[j]=float(np.minimum(sums,3.).sum()) if not disabled else 0.
        scores=dict(zip(subset,geom))
        guard=[j for j in subset if scores[j]>=.95*high]
        use=task and high>0 and len({task_gain[j] for j in guard})>1
        if use:
            j=min(guard,key=lambda j:(-task_gain[j],-scores[j],names[j]))
        else:
            j=min(subset,key=lambda j:(-scores[j],names[j]))
            fallback+=1
        sealed={r['site']:r for r in rr[i]}
        assert set(sealed)=={names[k] for k in subset}
        for candidate in subset:
            r=sealed[names[candidate]]
            assert abs(scores[candidate]-float(r['geometry_gain']))<1e-9
            assert abs(task_gain[candidate]-float(r['task_gain']))<1e-10
            assert (candidate in guard)==(r['in_geometry_guard']=='True')
        rows_checked+=len(subset)
        assert s['site']==names[j] and s['feasible_count']==len(subset)
        assert s['remaining_quota_before']=={k:v for k,v in quota.items() if v}
        picks.append(str(names[j]))
        quota[labels[j]]-=1
        nh+=(g[j]>0)
        nt+=(bins[j]>=0)
        current.remove(j)
    assert sum(quota.values())==0
    return picks,rows_checked,fallback


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    run=parser.parse_args().run
    design=read(ARCH/'tables/selector_input.json')
    sites={s['site']:s for s in design['sites']}
    labels={k:s['stratum'] for k,s in sites.items()}
    fixed=set(design['fixed_m36_sites'])
    assigned=Counter(labels[k] for k in fixed)
    scouts={s['id'] for s in design['scouts']}
    assert fixed=={k.split('_')[0] for k in read(ICL/'lists/groups.json')['M36'] if k.endswith('_h018')}
    names,geom,bins,identity=regenerate(R/'review'/run,design)
    reports={}
    names_to_strata=[labels[k] for k in names]
    for budget in (36,18):
        root=R/'icl'/f'select_quota{budget}_001'
        primary=root/'choose/primary'
        shadow=root/'choose/hidden_absent'
        products={p.name:sha(p) for p in primary.iterdir()}
        assert products=={p.name:sha(p) for p in shadow.iterdir()}==read(root/'seal.json')['products']
        slots,fractions=hamilton(assigned,budget)
        metadata=read(root/'selector_input.json')
        assert slots==metadata['quota']
        for field in ('scouts','sites','K','width','height','floor_z'):
            assert design[field]==metadata[field]
        members=read(primary/'selected_sites.json')
        scores=0
        selected={}
        fallback={}
        for mode in ('GQ','TQ','task_off'):
            group=f'{mode}{budget}' if mode!='task_off' else f'TQ{budget}_task_off'
            idx=read(primary/f'steps_{group}.json')
            picked,checked,fb=solve(names,geom,bins,names_to_strata,slots,idx,table(primary/f'scores_{group}.csv'),mode!='GQ',mode=='task_off')
            scores+=checked
            fallback[group]=fb
            selected[mode]=picked
            if mode!='task_off':
                assert members[group]==picked
        assert selected['task_off']==selected['GQ']
        if budget==18:
            rng=np.random.Generator(np.random.PCG64(16018))
            picked=[]
            for k,n in sorted(slots.items()):
                if n:
                    pool=sorted(name for name in names if labels[name]==k)
                    picked+=rng.choice(pool,size=n,replace=False).tolist()
            assert members['MQ18']==sorted(picked)
        else:
            members['M36']=sorted(fixed)
        groups=read(SEL/f'groups_quota{budget}.json')
        for label,roster in members.items():
            assert Counter(labels[k] for k in roster)==Counter(slots)
            group=groups[label] if label!='M36' else read(ICL/'lists/groups.json')['M36']
            assert len(group)==len({k.split('_')[0] for k in group})==362
            assert scouts<=set(group) and {k.split('_')[0] for k in group if k.endswith('_h018')}==set(roster)
        receipt=read(root/'_state/choose/primary.json')
        commit=receipt['source']['head']
        roster_lock='05b620a291128da58d79eec422c621866cf70f1c' if budget==36 else subprocess.check_output(
            ['git','log','-1','--format=%H','--diff-filter=A','HEAD','--','study/phase16/evidence/selection/groups_quota18.json'],
            cwd=REPO,text=True).strip()
        subprocess.run(['git','merge-base','--is-ancestor',commit,roster_lock],cwd=REPO,check=True)
        relative=f'study/phase16/evidence/selection/groups_quota{budget}.json'
        assert subprocess.check_output(['git','show',roster_lock+':'+relative],cwd=REPO)==(REPO/relative).read_bytes()
        untracked=[]
        relevant=['scripts/phase15/select_features.py','scripts/phase15/select_worker.py','scripts/phase14/guided.py','scripts/phase16/selection_quota.py']
        for p in relevant:
            assert sha(REPO/p)==receipt['code'][p]
            check=subprocess.run(['git','show',commit+':'+p],cwd=REPO,capture_output=True)
            if check.returncode==0:
                assert check.stdout==(REPO/p).read_bytes()
            else:
                assert '?? '+p in receipt['source']['changes']
                untracked.append(p)
            assert subprocess.check_output(['git','show',roster_lock+':'+p],cwd=REPO)==(REPO/p).read_bytes()
        regions=Counter()
        directions=Counter()
        for k,v in slots.items():
            region,axis=k.split('_a')
            regions[region]+=v
            directions[str(int(axis)*45)]+=v
        reports[str(budget)]=dict(reference_shares=fractions,actual_quota=slots,low_by_region=regions,
                   low_by_optical_yaw_deg=directions,positive_strata=sum(n>0 for n in slots.values()),
                   score_rows_recreated=scores,task_fallback_rounds=fallback['TQ'+str(budget)],
                   low_difference_each_side=len(set(selected['TQ'])-set(selected['GQ'])),
                   common_scouters=72,additional_high=362-budget-72,additional_low=budget,
                   choice_launch_commit=commit,selection_lock_commit=roster_lock,untracked_at_launch=untracked,
                   exact_worker_code_bound_to_receipt=True,shadow_identical_files=len(products))
    payload=dict(anonymous_input=identity,station_sets=reports,
          isolates='Only the four historical geometry and feature modules and the reviewer entrypoint; 72 high RGB and depth files; known poses and K. No query, hidden pixels, candidate scores or historical selected A frames reached the worker.')
    (R/'review'/run/'receipt.json').write_text(json.dumps(payload,indent=2)+'\n')
    published=EVIDENCE/'review/independent/quota_18_36.json'
    if published.exists():
        previous=read(published)
        assert reports==previous['station_sets']
        assert all(previous['anonymous_input'][k]==v for k,v in identity.items() if k!='actual_opens_sha256')
        print('Verified both published rosters and all marginal scores; fresh opening trace:',identity['actual_opens_sha256'])
    else:
        publish('quota_18_36',payload)


if __name__=='__main__':
    main()
