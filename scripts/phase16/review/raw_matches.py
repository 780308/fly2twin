"""Run a separate locked worker with new SIFT or LoFTR model load, then lift and solve independently."""
import argparse
import contextlib
import fcntl
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

import numpy as np
from .common import A, LIST, OLD, Q, R, REPO, WORK, publish, read, rgb, rows, sha, z
from .cross import digest
from .estimator import verify_fit, verify_z

MODEL = OLD.parent/'tools/loftr/loftr_indoor.ckpt'


def unique(data, tool):
    if tool=='SIFT':
        return data
    chosen = []
    seen_source,seen_target = set(),set()
    for i in np.argsort(-data[:,4],kind='stable'):
        x,y,u,v = np.floor(data[i,:4]+.5).astype(int)
        if not (0<=x<640 and 0<=y<480 and 0<=u<640 and 0<=v<480):
            continue
        if (x,y) not in seen_source and (u,v) not in seen_target:
            seen_source.add((x,y))
            seen_target.add((u,v))
            chosen.append(i)
        if len(chosen)==2048:
            break
    return data[chosen].astype(float)


def run_worker(root, tool, arrays):
    root.mkdir(parents=True,exist_ok=False)
    route = REPO/'scripts/phase16/review/pixel_worker.py'
    env = REPO.parent/'s20_work/method_baselines/environments/p1_3dgs'
    cmd=['bwrap','--unshare-all','--new-session','--die-with-parent','--clearenv',
         '--proc','/proc','--tmpfs','/tmp','--symlink','usr/bin','/bin','--symlink','usr/lib','/lib',
         '--symlink','usr/lib64','/lib64','--dev','/dev','--ro-bind','/usr','/usr',
         '--ro-bind',str(env),'/opt/python','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache',
         '--ro-bind',str(route),'/code/pixels.py','--setenv','HOME','/tmp','--setenv','PATH','/usr/bin:/bin',
         '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','4','--setenv','MKL_NUM_THREADS','4',
         '--setenv','PYTHONNOUSERSITE','1','--setenv','CUDA_VISIBLE_DEVICES','0' if tool=='X' else '']
    gpu_free=None
    if tool=='X':
        assert sha(MODEL)=='d73c54720370ba0690cd477e38404a626e881292cc0be09a6801da0cc6f53198'
        cmd.extend(['--ro-bind','/sys','/sys','--ro-bind',str(MODEL),'/model/indoor.ckpt',
                    '--ro-bind',str(OLD.parent/'tools/kornia'),'/deps','--setenv','PYTHONPATH','/deps'])
        for d in ['nvidia0','nvidiactl','nvidia-uvm','nvidia-uvm-tools']:
            cmd.extend(['--dev-bind','/dev/'+d,'/dev/'+d])
    trace=root/'opens'
    trace.touch()
    cmd.extend(['--bind',str(trace),'/tmp/opens','--chdir','/code','--','strace','-f','-qq','-yy','-z',
                '-e','trace=open,openat','-o','/tmp/opens','/opt/python/bin/python','-B','/code/pixels.py',tool])
    inp=root/'input.npy'
    np.save(inp,arrays,allow_pickle=False)
    with (WORK/'.phase12-gpu0.lock').open('a+') if tool=='X' else contextlib.nullcontext() as lock:
        if tool=='X':
            fcntl.flock(lock,fcntl.LOCK_EX)
            gpu_free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free',
                         '--format=csv,noheader,nounits'],text=True).strip())
            assert gpu_free>=4100
        disk_free=shutil.disk_usage(root).free/2**30
        assert disk_free>=50
        with inp.open('rb') as f,(root/'raw.npy').open('wb') as g:
            subprocess.run(cmd,stdin=f,stdout=g,check=True)
    return dict(worker_sha256=sha(route),input_sha256=sha(inp),trace_sha256=sha(trace),
                disk_free_gib=round(disk_free,1),gpu_free_mib=gpu_free)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tool',choices=['X','SIFT'],required=True)
    ap.add_argument('--run',required=True)
    args=ap.parse_args()
    cams=rows(LIST/'gallery_low.json')
    cross=R/'room/cross_001'
    names=[]
    for i in range(4):
        q=f'confirm{i}_00_h018'
        for ref in ['A','W']:
            rank=read(cross/'rank'/ref/'ranks.json')['ranking'][q]
            names.append((q,rank[0]))
    arrays=np.stack([np.stack([rgb(Q,q),rgb(A,g)]) for q,g in names])
    root=R/'review'/args.run
    info=run_worker(root,args.tool,arrays)
    with (root/'raw.npy').open('rb') as f:
        data,n=np.load(f,allow_pickle=False),np.load(f,allow_pickle=False)
        assert not f.read(1)
    saved={}
    for i in range(4):
        path=R/'room/dev_001/full'/args.tool/f'shard_{i}/solve/pairs.json'
        saved.update({(row['q'],row['g']):row for row in read(path) if (row['q'],row['g']) in names})
    output=[]
    chunks=np.split(data,np.cumsum(n)[:-1])
    for pair,p in zip(names,chunks,strict=True):
        q,g=pair
        row=saved[pair]
        assert sha256(p.tobytes()).hexdigest()==row['native_sha'] and len(p)==row['raw']
        filtered=unique(p,args.tool)
        assert digest(filtered)==row['points_sha']
        depth=z(A,g)
        verify_z(filtered,depth,row)
        verify_fit(filtered,depth,np.asarray(cams[g]['c2w']),row)
        output.append(dict(q=q,g=g,native=len(p),matches=len(filtered),depth=row['depth'],
                           status=row['status'],native_sha256=row['native_sha']))
    publish(args.run,dict(tool=args.tool,worker='bwrap process using anonymous original pairs',**info,pairs=output))


if __name__=='__main__':
    main()
