"""Seal a server inventory and publish only its summaries, hashes and job receipts.

Run once, after all science jobs. Verification takes the frozen job list from the public
index so that later archive checks, reports and other independent replays cannot change it.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

from .recheck import E, B, read, digest, fingerprint, require


def hash_large(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(2**20),b''):
            h.update(part)
    return h.hexdigest()


def operation(folder):
    def content(key):
        return (folder/key).read_text().strip()
    lines = content('time').splitlines()
    elapsed = next(x.split()[-1] for x in lines if 'Elapsed (wall clock)' in x)
    seconds = 0.
    for number in elapsed.split(':'):
        seconds = seconds * 60 + float(number)
    rss = int(next(x.split()[-1] for x in lines if 'Maximum resident' in x))
    command = content('command.sh')
    # Publish module invocations only. Download shell fragments and ad hoc snippets stay local.
    if ' -m scripts.' not in command and ' -m unittest ' not in command:
        command = None
    if command:
        require(not re.search(r'(?i)(secret|token|authorization|password|://|\.ssh/)',command),
                ('private invocation',folder))
    return dict(start=content('start'), end=content('end'), exit=int(content('exit')),
                elapsed_s=round(seconds,3), user_s=float(next(x.split()[-1] for x in lines if 'User time' in x)),
                rss_kib=rss, pid=int(content('pid')), git_head=content('commit'),
                operation=str(folder), command=command,
                sha256={k:digest(folder/k) for k in ('command.sh','log','status','time')})


def collect(path):
    """Relative path, bytes, file digest, with no scan pixels written to the repository."""
    files = {}
    for p in sorted(path.rglob('*') if path.is_dir() else [path]):
        if not p.is_file() or set(p.parts) & {'.git','__pycache__'}:
            continue
        require(not p.is_symlink(),('unexpected symlink',p))
        key = str(p.relative_to(path)) if p!=path else p.name
        files[key] = [p.stat().st_size,hash_large(p)]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',help='unique server directory name, omit to verify the last snapshot')
    args = parser.parse_args()
    r = Path(read(B/'dev_001.json.gz')['server']).parents[1]
    record = E/'runs.json'
    if args.seal:
        require(re.fullmatch('[a-z0-9_]+',args.seal) is not None, 'name')
        vault = r/'inventory'/args.seal
        vault.mkdir(parents=True, exist_ok=False)
        jobs = sorted(p.name for p in (r/'operations').iterdir() if (p/'exit').exists())
        folders = [str(p.relative_to(r)) for parent in ('room','icl','external','review')
                   for p in sorted((r/parent).iterdir()) if not p.name.startswith('archive_')]
    else:
        data = read(record)
        vault = Path(data['server_inventory'])
        jobs, folders = list(data['operations']), list(data['outputs'])
    operations = {name:operation(r/'operations'/name) for name in jobs}
    outputs = {}
    for name in folders:
        records = collect(r/name)
        payload = json.dumps(records, ensure_ascii=False, separators=(',',':')).encode()
        dest = vault/(name.replace('/','__')+'.json.gz')
        if args.seal:
            dest.write_bytes(gzip.compress(payload,mtime=0))
        require(read(dest)==records,('changed output',name))
        outputs[name] = dict(path=str(r/name), files=len(records), bytes=sum(a[0] for a in records.values()),
                             sha256=fingerprint(records), manifest=str(dest), compressed_sha256=digest(dest))
        if len(records)>100:
            print('verified',name,len(records),outputs[name]['bytes'],flush=True)
    doc = dict(root=str(r), server_inventory=str(vault), job_script_sha256=digest(r/'job'),
               preflight_sha256=digest(r/'preflight.sh'), operations=operations, outputs=outputs)
    if args.seal:
        record.write_text(json.dumps(doc, ensure_ascii=False,indent=2)+'\n')
    require(doc==read(record),'manifest changed')
    print('PASS',len(jobs),'jobs,',len(outputs),'output roots,',
          sum(d['bytes'] for d in outputs.values()),'bytes, public index',digest(record))


if __name__=='__main__':
    main()
