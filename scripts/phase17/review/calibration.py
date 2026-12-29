"""Independently verify the maximum correctly localized old singleton threshold."""
import argparse
import csv
import gzip
from .commons import read, save, sha
from .source import E, REPO, R17, old_batch, prepare


def export(out):
    (out/'fit_input').mkdir(parents=True)
    lock=read(E/'development.json')
    with gzip.open(REPO/'study/phase16/evidence/tables/queries.csv.gz','rt') as f:
        old=list(csv.DictReader(f))
    rows=[]
    for batch, hist in [('dev','dev_001'),('icl','regAlex11_001')]:
        qs=sorted(r['q'] for r in old if r['run']==hist and r['tag']=='AlexNet_V11_A_X' and
                  int(r['solved5'])==1 and int(r['C'])==1)
        found=prepare(old_batch(batch,'AlexNet','V11'), qs, 'X', out/'fit_input',lock['parents'][batch],len(rows))
        for entry in found:
            rows.append(dict(batch=batch,tag='AlexNet_V11_X',**entry))
    save(out/'mapping.json',rows)


def compare(name):
    origin=read(E/'review'/(name+'.json'))
    calibration=read(E/'calibration.json')
    official=read(E/'tau.json')['tau']
    by_scene={}
    for case in origin['cases']:
        primary=case['B']['scores']['V-held']
        assert len(primary['candidates'])==1 and sum(f['status']=='SOLVED' for f in case['fit'])==1
        d=primary['candidates'][0]['d']
        other=calibration['samples']['V-held'][case['batch']][case['q']]
        if d is None:
            assert other is None
        else:
            assert abs(d-other)<1e-12
        by_scene.setdefault(case['batch'],{})[case['q']]=d
    for batch, rows in by_scene.items():
        assert set(rows)==set(calibration['samples']['V-held'][batch])
    available={batch:[(v,q) for q,v in rows.items() if v is not None] for batch,rows in by_scene.items()}
    maximum=max(v for vals in available.values() for v,q in vals)
    assert abs(maximum-official['V-held'])<1e-12
    result=dict(seen_correct_singleton=len(origin['cases']),independent=by_scene,
                available={b:len(v) for b,v in available.items()}, independent_max=maximum,
                official_tau=official['V-held'], absolute_difference=abs(maximum-official['V-held']),
                maxima={b:max(v) for b,v in available.items() if v}, source_sha=sha(E/'tau.json'))
    save(E/'review'/(name+'_tau.json'),result)
    print(result['available'],maximum,official['V-held'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('action',choices=['export','compare'])
    args=parser.parse_args()
    if args.action=='export':
        export(R17/'review'/args.run)
    else:
        compare(args.run)
