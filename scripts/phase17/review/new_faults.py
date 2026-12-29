"""Exercise the released natural failure cases, the sealed chronology, and exact fit/window bindings."""
import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
from .commons import read, save, sha
from .crosscheck import checked, get_fits
from .faults import require_failure
from .plans import verify
from .source import E,R17


def check_time(start, end, sealed, graded):
    assert datetime.fromisoformat(start) <= datetime.fromisoformat(end) <= datetime.fromisoformat(sealed) <= datetime.fromisoformat(graded)


def run(name):
    reference=read(E/'review/confirmed_001.json')['cases']
    case,=[r for r in reference if r['q']=='new1_08_h018' and r['batch']=='room17' and r['tag']=='AlexNet_V11_X']
    root=R17/'deploy/room17_AlexNet_V11_001'
    tag,q=case['tag'],case['q']
    five=read(root/'pool/candidates.json')[tag][q]
    fit=get_fits(root/'pool/pnp/support.jsonl.gz')
    main=read(root/'visual/features.json')[tag][q]
    actual=read(root/'decisions.json')[tag][q]['plans']
    tau=read(E/'tau.json')['tau']
    report=[]
    def gate(five=five,fit=fit,visible=main):
        return checked(five,fit,visible,case,'room17',tag)
    gate()
    report.append(require_failure('omit natural alternative',lambda:gate(five=five[:4])))
    rep=deepcopy(main); rep['five'][3]=rep['five'][0]
    report.append(require_failure('duplicate ranked estimate',lambda:gate(visible=rep)))
    rep=deepcopy(five); rep[2]['g']='tampered_reference'
    report.append(require_failure('substitute top-five ID',lambda:gate(five=rep)))
    j=next(r['slot'] for r in five if r['status']=='SOLVED')
    altered=list(fit); altered[j]=deepcopy(fit[j]); altered[j][0]['initial'][0]=-1
    report.append(require_failure('change LM index',lambda:gate(fit=altered)))
    rep=deepcopy(main); k=next(i for i,r in enumerate(rep['five']) if r['status']=='SOLVED')
    rep['five'][k]['render'][0]['hit']='0'*64
    report.append(require_failure('substitute synthetic hit mask',lambda:gate(visible=rep)))
    rep=deepcopy(actual); rep['V-held']['rank']=0
    report.append(require_failure('false winner',lambda:verify(case,rep,tau)))
    rep=deepcopy(actual); rep['B/V-held']['rejected']=True
    report.append(require_failure('false active refusal',lambda:verify(case,rep,tau)))
    launch=read(root.with_suffix('.launch.json'))
    sealed=read(R17/'sealed_001/seal.json')
    released=read(R17/'confirm_eval_001/seal.json')
    check_time(launch['started'],launch['ended'],sealed['time'],released['finished'])
    report.append(require_failure('score before blind seal',lambda:check_time(launch['started'],launch['ended'],sealed['time'],launch['started'])))
    record={}
    for batch in ('room17','route17'):
        eva=read(R17/'confirm_eval_001'/(batch+'.json'))['results']
        info={}
        for tag, group in eva.items():
            d=read(R17/'deploy'/(batch+'_'+tag.rsplit('_',1)[0]+'_001')/'decisions.json')[tag]
            rows=[]
            for q, e in group.items():
                if sum(c is not None for c in e['candidates'])!=1:
                    continue
                m=e['methods']['B0']; b=d[q]['plans']['B/V-held']
                rows.append(dict(q=q,correct=m['correct'],severe=m['severe'],rotation_deg=m['r'],metres=m['t'],
                                 d=b['d'],tau=b['tau'],rejected=b['rejected'],evidence=b['verified'],reason=b['reason']))
            info[tag]=dict(n=len(rows),correct=sum(r['correct'] for r in rows),severe=sum(r['severe'] for r in rows),
                           rejected_severe=sum(r['rejected'] and r['severe'] for r in rows),
                           rejected_correct=sum(r['rejected'] and r['correct'] for r in rows),
                           errors=[r for r in rows if not r['correct']])
        record[batch]=info
    save(E/'review'/(name+'.json'),dict(case=case['q'],fault_copies=report,singletons=record))
    print('detected',len(report),'singleton strata',sum(map(len,record.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    args=p.parse_args()
    run(args.name)
