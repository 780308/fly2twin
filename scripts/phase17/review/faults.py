"""Exercise recorded failures using throwaway copies and independent reconstruction."""
import argparse
from copy import deepcopy
from pathlib import Path
import tempfile
import numpy as np
from .commons import array_sha, read, save
from .crosscheck import checked, get_fits
from .fit import estimate
from .plans import verify
from .source import E, R17
from .visual import BLOCKS, decide, describe, field, reject


def require_failure(name, fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError) as exc:
        return dict(test=name, result='DETECTED', exception=type(exc).__name__)
    raise AssertionError('Corruption accepted: '+name)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    args=parser.parse_args()
    root=R17/'review'/args.run
    root.mkdir(exist_ok=False)
    source=R17/'review/old_001'
    old=read(E/'review/old_001.json')
    tau=read(E/'tau.json')['tau']
    case,= [r for r in old['cases'] if r['batch']=='confirm' and r['tag']=='AlexNet_V11_X' and r['q']=='new2_01_h018']
    tag,q=case['tag'],case['q']
    pool=R17/'restore_001/confirm/hall'
    five=read(pool/'candidates.json')[tag][q]
    fits=get_fits(pool/'pnp/support.jsonl.gz')
    feature=read(R17/'visual_001/confirm/hall/features.json')[tag][q]
    def check(five=five, fits=fits, feature=feature,case=case):
        return checked(five,fits,feature,case,'confirm',tag)
    check()
    report=[]
    report.append(require_failure('drop fifth candidate', lambda:check(five=five[:-1])))
    report.append(require_failure('repeat candidate', lambda:check(five=five[:4]+[five[1]])))
    mutated=deepcopy(five)
    mutated[0]['g']='unranked'
    report.append(require_failure('replace top five ID',lambda:check(five=mutated)))
    slot=next(r['slot'] for r in five if r['status']=='SOLVED')
    mutated=list(fits)
    mutated[slot]=deepcopy(fits[slot])
    mutated[slot][0]['initial'][0]=-1
    report.append(require_failure('alter fitted index',lambda:check(fits=mutated)))
    mutated=deepcopy(feature)
    for r in mutated['five']:
        if r['status']=='SOLVED':
            r['render'][0]['hit']=array_sha(np.ones((480,640),bool))
            break
    report.append(require_failure('treat every filled pixel as a hit',lambda:check(feature=mutated)))
    mutated=deepcopy(feature)
    item=next(r for r in mutated['five'] if r['status']=='SOLVED')
    item['render'][0]['rgb']=item['q_sha']
    report.append(require_failure('substitute observed W RGB for the rendered A image',lambda:check(feature=mutated)))
    row,= [r for r in read(source/'mapping.json') if r['q']==q and r['tag']==tag]
    with np.load(source/'fit_input'/row['packet'],allow_pickle=False) as data:
        parts=np.split(data['points'],data['counts'].cumsum()[:-1])
        ref=next(j for j,r in enumerate(case['fit']) if r['status']=='SOLVED')
        bad=(ref+1)%5
        raw=parts[ref]
        from .replay import compare_estimate
        def check_numeric(dep,cam):
            est,_,_=estimate(raw,dep,cam,'X')
            compare_estimate(case['fit'][ref],est)
        report.append(require_failure('swap reference camera',lambda:check_numeric(data['z'][ref],data['poses'][bad])))
        report.append(require_failure('swap reference optical depth',lambda:check_numeric(data['z'][bad],data['poses'][ref])))
    plan=read(R17/'old_blind_001/confirm.json')['decisions'][tag][q]['plans']
    mutated=deepcopy(plan)
    mutated['V-held']['rank']=0
    report.append(require_failure('forge winner',lambda:verify(case,mutated,tau)))
    mutated=deepcopy(plan)
    mutated['B/V-held']['rejected']=True
    report.append(require_failure('forge rejection',lambda:verify(case,mutated,tau)))
    from .replay import completed
    # A modified file is presented as a cache parent without touching the original.
    names={'/input/'+p.name:p for p in sorted((source/'fit_input').glob('*.npz'))}
    with tempfile.TemporaryDirectory(dir=root) as folder:
        altered=Path(folder)/'changed.npz'
        altered.write_bytes(b'replaced parent bytes')
        names['/input/'+case['case']+'.npz']=altered
        report.append(require_failure('replace a parent of a completed candidate cache',
                                      lambda:completed(source/'fit','fit',names)))
    # Fixed, fully visible black surface with a flat query has no textured evidence.
    black=np.zeros((480,640,3),np.uint8)
    z=np.ones((480,640),np.float32)
    desc,tex=describe(black)
    uv={k:np.empty((0,2)) for k in ('valid','initial','final')}
    f=field(desc,tex,black,z,uv)
    empty=decide([dict(inliers=17,median_px=1.,rank=2)], [f])
    assert empty['B0']==2 and all(not item['evidence'] and item['rank']==2 for item in empty['scores'].values())
    assert reject(empty,.75)==('INSUFFICIENT_EVIDENCE',2)
    assert reject(decide([],[]),.75)==('NO_SOLUTION',None)
    fixture=dict(type='synthetic flat query and real black surface at z=1m',query_texture=int(tex.sum()),
                 Vheld=empty['scores']['V-held'],refusal=reject(empty,.75),zero=reject(decide([],[]),.75))
    result=dict(source='original artifacts read-only, faults applied to fresh in-memory copies or a private temporary file',
                detected=report,fixtures=fixture)
    save(E/'review'/(args.run+'.json'),result)
    print('detected',len(report),'fault copies',fixture['refusal'])

if __name__=='__main__':
    main()
