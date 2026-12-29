"""Fingerprint immutable large run directories and the small, portable evidence subset."""
import argparse
import json
from pathlib import Path
import re

from .recount import STUDY, REPO, sha, require, js

EVIDENCE=STUDY/'evidence'
ROOT=REPO.parent/'fly2twin_work/phase15_task_real2sim'
LARGE={
    'icl':['intake_002','demo_001','geometry_001','pilot_001','replay_001','select_calibration_001',
           'select_001','build_001','acquisition_001','trace_001','cases_001','loss_002'],
    'room':['prep_001','release_001','build_001','formal_001','rebuild_001','repeat_001','rank_trace_001',
            'sensor_review_002','review_001'],
    'tools':['loftr','kornia']}


def run_index():
    from scripts.phase12.runtime import files, fingerprint
    rows=[]
    for scene,items in LARGE.items():
        for run in items:
            root=ROOT/scene/run
            manifest=files(root)
            paths=[root/f for f in manifest]
            rows.append(dict(scene=scene,run=run,root=str(root),count=len(paths),
                bytes=sum(p.stat().st_size for p in paths),digest=fingerprint(manifest)))
    return rows


def operations():
    for op in sorted((ROOT/'operations').iterdir()):
        if (not (op/'exit').is_file() or op.name.startswith(('publish_','remote_check','inventory_','recheck_',
                'negative_','verify_package_','docs_','clean_','manifest_','portable_'))):
            continue
        def get(name):
            return (op/name).read_text().strip()
        duration=re.search(r'Elapsed \(wall clock\) time .*?: ([0-9:.]+)',get('time'))
        seconds=0.
        for unit in duration.group(1).split(':'):
            seconds=seconds*60+float(unit)
        rss=int(re.search(r'Maximum resident set size .+?:\s+(\d+)',get('time')).group(1))
        yield dict(job=op.name,version=get('commit'),pid=get('pid'),start=get('start'),end=get('end'),
                   exit=get('exit'),wall_s=round(seconds,3),supervisor_max_rss_kib=rss,command=sha(op/'command.sh'),
                   log=sha(op/'log'),time=sha(op/'time'))


def large(verify):
    from .tables import table,rows
    from scripts.phase12.runtime import write
    inventory=EVIDENCE/'tables/server.csv'
    records=run_index()
    if verify:
        require([{k:str(v) for k,v in r.items()} for r in records]==rows(inventory),'server fingerprints')
    else:
        table(inventory,records)
        table(EVIDENCE/'tables/operations.csv',list(operations()))
        check=ROOT/'operations/preflight_001'
        write(EVIDENCE/'review/preflight.json',{'script':sha(check/'check.sh'),'output':sha(check/'check.log'),
            'launcher':sha(ROOT/'job'),'original_inputs':sha(check/'original-files.sha256')})
    print('PASS',len(records),'directories',sum(x['count'] for x in records),'files',sum(x['bytes'] for x in records),'logical bytes')


def portable(verify):
    """Do not include mutable reports or the manifest's own bytes."""
    dest=EVIDENCE/'manifest.json'
    if verify:
        docs=js(dest)
        require('study/phase15/evidence/tables/attempts.csv.gz' in docs,'manifest entries')
        for key,digest in docs.items():
            path=REPO/key
            require(path.resolve().is_relative_to(REPO) and sha(path)==digest,'file digest',key)
        return len(docs)
    roots=[EVIDENCE,STUDY/'room',REPO/'scripts/phase15']
    paths=[f for folder in roots for f in folder.rglob('*') if f.is_file() and f!=dest and
           '__pycache__' not in f.parts and f.suffix not in ('.md','.so','.pyc')]
    paths+=[STUDY/'protocol.md']
    result={str(p.relative_to(REPO)):sha(p) for p in sorted(paths)}
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('sealed',len(result),'portable files')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('server','portable'))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.mode=='server':
        large(args.verify)
    else:
        portable(args.verify)
