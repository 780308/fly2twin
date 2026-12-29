"""Run only after release for scoring. Audit all new truth-side labels and select the preregistered cases."""
import argparse
from pathlib import Path
from .commons import read, save, sha
from .source import E, R17
from .truth import audit


def prepare(out):
    lock_path=E/'locks/confirmation.json'
    lock=read(lock_path)
    blind=R17/'sealed_001/seal.json'
    released=R17/'confirm_eval_001'
    seal=read(released/'seal.json')
    assert seal['blind']==sha(blind) and read(blind)['lock']==sha(lock_path)
    reports={}
    jobs=[]
    for batch in ('room17','route17'):
        source=Path(read(R17/'scene/inputs.json')[batch]['truth'])
        assert sha(source)==lock['scene_query_plans_sha256'][batch]
        gt=read(source)['frames']
        truth={r['id']:r['c2w'] for r in gt}
        assert len(gt)==len(truth)==40
        evaluation=released/(batch+'.json')
        assert sha(evaluation)==seal['files'][batch+'.json']
        recorded=read(evaluation)
        assert recorded['gt']==truth
        reports[batch]={}
        for desc,var in [('AlexNet','V11'),('NetVLAD','V11'),('AlexNet','V00')]:
            name=f'{batch}_{desc}_{var}_001'
            root=R17/'deploy'/name
            launch=root.with_suffix('.launch.json')
            check=read(blind)['jobs'][name]
            assert sha(launch)==check['launch'] and sha(root/'decisions.json')==check['decision']
            entry=read(launch)
            assert entry['status']=='complete' and entry['exit']==0
            for f in ('visual/features.json','decisions.json','rank/ranks.json'):
                assert sha(root/f)==entry['products'][f]
            features=read(root/'visual/features.json')
            policy=read(root/'decisions.json')
            result=audit(features,policy,recorded['results'],truth)
            del result['primary']
            reports[batch][name]=result
            segments={}
            for r in gt:
                segments.setdefault(r['segment'], []).append(r['id'])
            ids={min(v) for v in segments.values()}
            assert len(ids)==4
            diagnostics={}
            for tag in features:
                errors=[]
                for q, item in recorded['results'][tag].items():
                    methods=item['methods']
                    b0=methods['B0']
                    cross=methods.get('C/fallback')
                    if (b0 and not b0['correct']) or (cross and cross['severe'] and not (b0 and b0['severe'])):
                        errors.append(q)
                diagnostics[tag]=sorted(errors)
                ids.update(errors)
            reports[batch][name]['erroneous_baseline_or_fallback_severe']=diagnostics
            if (desc,var)==('AlexNet','V11'):
                tag='AlexNet_V11_X'
                conditions={}
                for q in sorted(truth):
                    c=recorded['results'][tag][q]['methods']
                    r=policy[tag][q]['plans']
                    five=features[tag][q]['five']
                    solved=sum(x['status']=='SOLVED' for x in five)
                    b=bool(c['B0'] and c['B0']['strict'])
                    h=bool(c['V-held'] and c['V-held']['strict'])
                    flags=dict(rescued=h and not b, lost=b and not h,
                               incorrect_refusal=bool(r['B/V-held']['rejected'] and c['B0']['correct']),
                               insufficient=r['V-held']['reason']=='INSUFFICIENT_EVIDENCE' or
                                            r['B/V-held']['reason']=='INSUFFICIENT_EVIDENCE',
                               zero=solved==0,one=solved==1,multiple=solved>1,
                               severe_single=bool(solved==1 and c['B0'] and c['B0']['severe']))
                    for k, test in flags.items():
                        conditions.setdefault(k,[])
                        if test:
                            conditions[k].append(q)
                first={k:min(v) if v else None for k,v in conditions.items()}
                ids.update(q for q in first.values() if q)
                reports[batch]['primary_first_by_predeclared_event']=first
            jobs.append(dict(batch=batch,run=name,tools=['X','SIFT'],queries=sorted(ids)))
    save(out/'spec.json',jobs)
    save(E/'review'/(out.name+'_truth.json'),dict(blind_seal=sha(blind),evaluation_seal=sha(released/'seal.json'),
                                                 checks=reports))
    print([{k:v for k,v in row.items() if k in ('run','queries')} for row in jobs])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    args=p.parse_args()
    out=R17/'review'/args.name
    out.mkdir(exist_ok=True)
    prepare(out)
