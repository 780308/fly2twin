"""Stream opaque samples across a read-only, networkless process boundary."""
import contextlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from scripts.phase12.runtime import REPO, DEFAULT, gpu, now, read, sha, storage, write
from scripts.phase12.runner import lock

WEIGHTS = {'rank':'7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02',
           'X':'d73c54720370ba0690cd477e38404a626e881292cc0be09a6801da0cc6f53198'}
ENTRIES = {'rank':'phase13/blind.py','X':'phase15/pixels.py','SIFT':'phase15/pixels.py',
           'PnP':'phase16/lift.py','AlexNet':'phase16/alex.py','NetVLAD':'phase16/vpr.py'}


WEIGHTS['AlexNet']=WEIGHTS['rank']
WEIGHTS['NetVLAD']='a67d9d897d3b7942f206478e3a22a4c4c9653172ae2447041d35f6cb278fdc67'


def dependencies(kind):
    cfg=read(DEFAULT)
    work=REPO/cfg['work']
    external=work/'phase16_localization_retrieval/external/vpr_d61b642'
    model={
        'AlexNet': REPO/cfg['torch_home']/'hub/checkpoints/alexnet-owt-7be5be79.pth',
        'X': work/'phase15_task_real2sim/tools/loftr/loftr_indoor.ckpt',
        'NetVLAD': external/'torch/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat'
    }.get(kind)
    if model:
        model=model.resolve(strict=True)
        if sha(model)!=WEIGHTS[kind]:
            raise RuntimeError('Model identity changed')
    return model,external.resolve()


def stream(out, kind, arrays):
    """Only numeric arrays on stdin. No project, identifiers, maps or home mounted."""
    out.mkdir(parents=True,exist_ok=False)
    cfg = read(DEFAULT)
    base = (REPO/cfg['cuda']).resolve()
    work = (REPO/cfg['work']).resolve()
    tools = work/'phase15_task_real2sim/tools'
    is_gpu = kind=='X'
    entry = REPO/'scripts'/ENTRIES[kind]
    mounts = {Path('/usr'):'/usr',base:'/opt/python',entry:'/code/entry.py',
              Path('/etc/ld.so.cache'):'/etc/ld.so.cache'}
    model,external=dependencies(kind)
    if kind in ('SIFT','PnP'):
        mounts[REPO/'scripts/phase14/localize/pnp.py']='/code/pnp.py'
    if kind=='PnP':
        mounts[REPO/'scripts/phase15/solve.py']='/code/solve.py'
    if kind=='AlexNet':
        mounts[REPO/'scripts/phase13/blind.py']='/code/blind.py'
        mounts[model]='/model/hub/checkpoints/'+model.name
    if kind=='NetVLAD':
        mounts[external/'hloc-src/hloc']='/deps/hloc'
        mounts[model]='/model/hub/netvlad/'+model.name
    if kind=='X':
        mounts[model]='/model/indoor.ckpt'
        mounts[tools/'kornia']='/deps'
    cmd = ['bwrap','--unshare-all','--new-session','--die-with-parent','--clearenv',
           '--proc','/proc','--tmpfs','/tmp','--symlink','usr/bin','/bin',
           '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--dev','/dev']
    if is_gpu:
        mounts[Path('/sys')]='/sys'
        for d in ('/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools'):
            cmd += ['--dev-bind',d,d]
    for src,dst in mounts.items():
        cmd += ['--ro-bind',str(src),dst]
    env = dict(PATH='/usr/bin:/bin',LC_ALL='C.UTF-8',HOME='/tmp',PYTHONNOUSERSITE='1',
               CUDA_VISIBLE_DEVICES='0' if is_gpu else '',TORCH_HOME='/model',PYTHONPATH='/deps',
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4',NUMEXPR_NUM_THREADS='1')
    for k,v in env.items():
        cmd += ['--setenv',k,v]
    for k in ('time','opens'):
        (out/k).touch()
        cmd+=['--bind',str(out/k),'/tmp/'+k]
    cmd += ['--chdir','/code','--','strace','-f','-qq','-yy','-z','-s','512','-e','trace=open,openat',
            '-o','/tmp/opens','/usr/bin/time','-v','-o','/tmp/time',
            '/opt/python/bin/python','-B','/code/entry.py',kind]
    inp=out/'stream.in'
    with inp.open('xb') as f:
        for array in arrays:
            np.save(f,array,allow_pickle=False)
    audit=dict(kind=kind,cmd=cmd,model=WEIGHTS.get(kind),source={str(k):sha(k) for k in mounts if k.is_file()},
               input_sha256=sha(inp), input_bytes=inp.stat().st_size, shapes=[list(a.shape) for a in arrays],
               free_gib=storage(cfg,out))
    start=time.monotonic()
    with lock(work/'.phase12-gpu0.lock') if is_gpu else contextlib.nullcontext():
        if is_gpu:
            audit['gpu']=gpu()
            if audit['gpu']['free_mib']<cfg['min_gpu_free_mib']:
                write(out/'audit.json',audit)
                raise RuntimeError('Insufficient GPU headroom')
        audit['started']=now()
        with inp.open('rb') as f,(out/'result').open('xb') as g,(out/'err').open('xb') as log:
            child=subprocess.Popen(cmd, stdin=f,stdout=g,stderr=log,close_fds=True)
            audit['pid']=child.pid
            write(out/'audit.json',audit)
            audit['exit']=child.wait()
        audit.update(ended=now(),seconds=time.monotonic()-start,sha256=sha(out/'result'))
        write(out/'audit.json',audit)
    if audit['exit']:
        raise RuntimeError((out/'err').read_text()[-1800:])
    inp.unlink()  # only temporary serialized copy, digest retained
    return out/'result'
