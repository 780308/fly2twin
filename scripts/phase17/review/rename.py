"""Two complete CPU SIFT-V-held launches on old ICL. Mask/replace truth and change query IDs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from .commons import read, save, sha
from .source import E, ICL, R17, REPO


PAIRS = [('confirm0_00_h018','zeta_h018'),('confirm0_03_h018','alpha_h018')]


def launch(root, attempt, swapped, pairs):
    scratch = root/attempt
    scratch.mkdir()
    names = [q[swapped] for q in pairs]
    query = scratch/'query'
    query.mkdir()
    for (old, _), target in zip(pairs, names, strict=True):
        shutil.copyfile(ICL/'capture/confirm/data/rgb'/(old+'.png'),query/(target+'.png'))
    # Entire lists directory is overlaid inside the outer read-only namespace.
    # Gallery calibration is still available in both launches.
    lists = scratch/'lists'
    lists.mkdir()
    shutil.copyfile(ICL/'lists/gallery_low.json', lists/'gallery_low.json')
    fake = lists/'confirm_low.json'
    if swapped:
        wrong = np.eye(4)
        wrong[:3,3] = [111,222,333]
        save(fake,dict(frames=[dict(id=q,c2w=wrong.tolist()) for q in names]))
    assert fake.exists() == swapped
    parent = scratch/'deploy'
    parent.mkdir()
    args = ['bwrap','--unshare-all','--new-session','--die-with-parent','--ro-bind','/','/',
            '--dev','/dev','--proc','/proc','--tmpfs','/tmp','--bind',str(parent),str(R17/'deploy'),
            '--ro-bind',str(lists),str(ICL/'lists'),'--chdir',str(REPO),'--',
            sys.executable,'-B','-m','scripts.phase17.deploy','--run','alias',
            '--scene',str(ICL/'package/M90/scene'),'--local',str(ICL/'observe/dev/A_M90/gallery'),
            '--cameras',str(ICL/'lists/gallery_low.json'),'--query',str(query),'--tool','SIFT',
            '--variant','V11','--descriptor','AlexNet','--strategy','V-held']
    save(scratch/'command.json',dict(cmd=args,ids=names,truth=sha(fake) if swapped else None))
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',CUDA_VISIBLE_DEVICES='',PXR_WORK_THREAD_LIMIT='4')
    with (scratch/'log').open('xb') as f:
        child = subprocess.run(args, stdout=f,stderr=subprocess.STDOUT,env=env)
    save(scratch/'exit.json',dict(exit=child.returncode))
    child.check_returncode()
    return parent/'alias'


def check(first, second, pairs):
    result={}
    for old, new in pairs:
        a=read(first/'poses.json')[old]
        b=read(second/'poses.json')[new]
        ignore={'component_s','selection_s'}
        assert {k:v for k,v in a.items() if k not in ignore} == {k:v for k,v in b.items() if k not in ignore}
        ranks=[read(path/'rank/ranks.json')['ranking'][q] for path,q in [(first,old),(second,new)]]
        assert ranks[0]==ranks[1]
        cov=[]
        for path,q in [(first,old),(second,new)]:
            rows = read(path/'visual/features.json')['AlexNet_V11_SIFT'][q]
            cov.append(([(r['g'],r['points_sha'],r['support_sha'],r['status'],r.get('estimate_c2w'))
                         for r in rows['five']], rows['A'][0]['scores'] if rows['A'] else {}))
        assert cov[0]==cov[1]
        result[old]=dict(alias=new,top5=ranks[0][:5],out={k:v for k,v in a.items() if k not in ignore})
    for path in [first,second]:
        rec=read(path.with_suffix('.launch.json'))
        assert rec['exit']==0 and rec['status']=='complete'
        assert not any('confirm_low.json' in p or '/lists/' in p or '/scored/' in p for p in rec['opened'])
        assert not any('/dev/nvidia' in arg for arg in rec['cmd'])
        assert set(rec['opened'])<=set(rec['mounts'])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--include-solved',action='store_true')
    args=p.parse_args()
    pairs=PAIRS if not args.include_solved else [PAIRS[1],('confirm0_04_h018','zeta_h018'),('confirm1_03_h018','beta_h018')]
    root=R17/'review'/args.run
    root.mkdir(exist_ok=True)
    one=launch(root,'absent',False,pairs)
    two=launch(root,'substituted',True,pairs)
    rows=check(one,two,pairs)
    if args.include_solved:
        assert sum(data['out']['pose'] is not None for data in rows.values()) == 2
    save(E/'review'/(args.run+'.json'),dict(module='scripts.phase17.deploy',scenario='CPU AlexNet V11 SIFT V-held',
         cases=rows,attempts=[sha(p.with_suffix('.launch.json')) for p in (one,two)]))
    print(rows)

if __name__=='__main__':
    main()
