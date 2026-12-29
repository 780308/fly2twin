"""Inventory the named review artifacts and their separately sealed anonymous workers."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import platform
import subprocess
import sys
from .commons import read, save, sha
from .source import E, R17


def receipt(name, deliverables):
    folder=R17/'review'/name
    products={}
    for group in ('fit', 'visual_0', 'visual_1'):
        seal=folder/group/'sealed.json'
        if seal.exists():
            doc=read(seal)
            start=read(folder/group/'launch.json')
            products[group]=dict(seconds=doc['seconds'],opened_sha=doc['trace_sha'],exit=doc['exit'],
                                 files=len(doc['outputs']),pid=start['pid'],seal_sha=sha(seal))
    for key in ('absent','substituted'):
        file=folder/key/'deploy/alias.launch.json'
        if file.exists():
            delta=read(file)
            products[key]=dict(pid=delta['pid'],started=delta['started'],ended=delta['ended'],
                               seconds=delta['seconds'],exit=delta['exit'],seal_sha=sha(file))
    files=list(folder.rglob('*'))
    times=[x.stat().st_mtime for x in files if x.is_file()]
    return dict(run=name,host_subdirectory='review/'+name,
                first_file_mtime_utc=datetime.fromtimestamp(min(times),timezone.utc).isoformat() if times else None,
                last_file_mtime_utc=datetime.fromtimestamp(max(times),timezone.utc).isoformat() if times else None,
                workers=products,public_evidence={p.name:sha(p) for p in deliverables})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('runs',nargs='+')
    args=p.parse_args()
    items=[]
    for name in args.runs:
        products=sorted((E/'review').glob(name+'*.json'))
        assert products, name
        items.append(receipt(name,products))
    root=Path(__file__).resolve().parent
    doc=dict(utc=datetime.now(timezone.utc).isoformat(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             python=sys.executable,version=platform.python_version(),env=sha(R17/'env'),role='independent reviewer',
             development_commit='07b16c18cfae0cc8f16e06f1362efe23beb7dcf2',
             software={p.name:sha(p) for p in sorted(root.iterdir()) if p.is_file()},runs=items)
    save(E/'review'/(args.name+'.json'),doc)


if __name__=='__main__':
    main()
