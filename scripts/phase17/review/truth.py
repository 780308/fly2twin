"""Post-seal evaluation only. Compare independent SE(3) errors and the published method labels."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from .commons import read, save, sha
from .source import E, HALL, ICL, REPO, R17


def metric(c2w, gt):
    estimate, actual = np.asarray(c2w), np.asarray(gt)
    t = np.linalg.norm(estimate[:3,3]-actual[:3,3])
    rot = actual[:3,:3].T @ estimate[:3,:3]
    omega = rot-rot.T
    sine = np.linalg.norm(omega[[2,0,1],[1,2,0]])/2
    angle = np.rad2deg(np.arctan2(sine, (np.trace(rot)-1)/2))
    return dict(t=float(t),angle=float(angle),correct=bool(t <= .5 and angle<=30),
                strict=bool(t<=.05 and angle<=5),severe=bool(t>1 or angle>60))


def verify_error(result, evaluated, maxima):
    if result is None:
        assert evaluated is None
        return
    for key in ('correct','strict','severe'):
        assert result[key] == evaluated[key]
    td, ad = abs(evaluated['t']-result['t']), abs(evaluated['r']-result['angle'])
    # arctan2(sin,cos) retains precision near zero and pi; acos loses precision there.
    assert td <= 1e-12 and ad < 3e-6,(td,ad)
    maxima[0] = max(maxima[0],td)
    maxima[1] = max(maxima[1],ad)


def audit(bank, plans, evals, truth):
    counts=Counter()
    mx=[0.,0.]
    outcomes={}
    for tag, group in bank.items():
        assert set(group)==set(plans[tag])==set(evals[tag])==set(truth)
        outcomes[tag]={}
        for q, data in group.items():
            observed=evals[tag][q]
            five=data['five']
            counts['queries']+=1
            errors=[metric(r['estimate_c2w'],truth[q]) if r['status']=='SOLVED' else None for r in five]
            for result,expected in zip(errors,observed['candidates'],strict=True):
                verify_error(result,expected,mx)
                counts['candidate_slots']+=1
                counts['candidate_errors']+=int(result is not None)
            bits={}
            for name, plan in plans[tag][q]['plans'].items():
                rank=plan['rank']
                result=None
                if rank:
                    assert not plan['rejected']
                    other=bank[tag[:-1]+'SIFT'][q]['five'] if plan['tool']=='SIFT' else five
                    row=other[rank-1]
                    assert row['rank']==rank and row['status']=='SOLVED'
                    result=metric(row['estimate_c2w'],truth[q])
                verify_error(result,observed['methods'][name],mx)
                if name in ('B0','V-held','B/V-held'):
                    bits[name]=None if result is None else [int(result[k]) for k in ('correct','strict','severe')]
                counts['method_slots']+=1
            outcomes[tag][q]=bits
    return dict(counts=dict(counts),max_translation_delta_m=mx[0], max_rotation_delta_deg=mx[1], primary=outcomes)


def historical():
    gtfile={'dev':HALL/'prep_001/lists/confirm_low.json','confirm':REPO/'study/phase16/evidence/locks/new_poses.json',
            'icl':ICL/'lists/confirm_low.json'}
    evaluation=R17/'old_eval_001'
    blind=R17/'old_blind_001'
    seal=read(evaluation/'seal.json')
    assert seal['blind']==sha(blind/'seal.json')
    reports={}
    for batch, source in gtfile.items():
        bank={}
        for folder in (R17/'visual_001'/batch).iterdir():
            bank.update(read(folder/'features.json'))
        rows=read(source)['frames']
        ground={r['id']:r['c2w'] for r in rows}
        assert len(ground)==len(rows)==40
        evaluated=read(evaluation/(batch+'.json'))
        assert sha(evaluation/(batch+'.json'))==seal['files'][batch+'.json'] and evaluated['gt']==ground
        result=audit(bank, read(blind/(batch+'.json'))['decisions'],evaluated['results'],ground)
        del result['primary']
        reports[batch]=dict(**result,gt_sha=sha(source))
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    args=parser.parse_args()
    values=historical()
    save(E/'review'/(args.run+'.json'),values)
    print({k:v['counts'] for k,v in values.items()})
