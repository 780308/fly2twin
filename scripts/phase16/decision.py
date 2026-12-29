"""Restrict the decision process to current rank, status, inlier count, and residual."""
import json
from pathlib import Path
import subprocess

from scripts.phase12.runtime import fingerprint,write,sha,read,now
from .ledger import code,stage


def top(ranks):
    out={}
    for q,ranking in ranks.items():
        if len(set(ranking))!=len(ranking) or len(ranking)<5:
            raise ValueError('Missing or repeated gallery IDs in '+q)
        out[q]=ranking[:5]
    return out


def decide(out,ranks,bank,*,check=False):
    five=top(ranks)
    qids=sorted(five)
    selected=[[bank[q,g] for g in five[q]] for q in qids]
    request=[]
    for q,rows in zip(qids,selected,strict=True):
        if any((r['q'],r['g'])!=(q,g) for r,g in zip(rows,five[q],strict=True)):
            raise ValueError('Pair ID mismatch')
        request.append([[r['status']=='SOLVED',r.get('inliers'),r.get('median_px')] for r in rows])
    params=dict(code=code(['phase16/choose.py','phase16/decision.py']),request=fingerprint(request),
                top=five,top_sha=fingerprint(selected),order='descending inliers, ascending median, current rank')
    def execute(path):
        trace=path/'opens'
        trace.touch()
        cmd=['bwrap','--unshare-all','--new-session','--die-with-parent','--clearenv',
             '--proc','/proc','--tmpfs','/tmp','--dev','/dev','--ro-bind','/usr','/usr',
             '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
             '--ro-bind',str(Path(__file__).with_name('choose.py')),'/decision.py',
             '--bind',str(trace),'/tmp/opens','--','/usr/bin/strace','-f','-qq','-z','-yy',
             '-s','512','-e','trace=open,openat','-o','/tmp/opens',
             '/usr/bin/python3','-IB','/decision.py']
        start=now()
        data=json.dumps(request,allow_nan=False)
        p=subprocess.run(cmd,input=data,text=True,capture_output=True,check=True)
        choices=json.loads(p.stdout)
        win={}
        for q,rows,(pos,sec) in zip(qids,selected,choices,strict=True):
            if not 0<=pos<=5:
                raise ValueError('Bad decision')
            item=rows[pos-1] if pos else {}
            win[q]=dict(chosen=pos,g=item.get('g'),status=item.get('status','NO_POSE'),
                        estimate_c2w=item.get('estimate_c2w'),choice_s=sec)
        write(path/'winners.json',win)
        write(path/'seal.json',dict(input=fingerprint(request),cmd=cmd,started=start,ended=now(),
              code=sha(Path(__file__).with_name('choose.py')),output=sha(path/'winners.json'),
              opens=sha(trace),n=len(win),exit=p.returncode))
    return stage(out,params,execute,check)
