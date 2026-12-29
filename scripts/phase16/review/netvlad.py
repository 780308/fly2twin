"""Re-extract six development embeddings with the upstream hloc model directly."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np


def worker():
    import torch
    from hloc.extractors.netvlad import NetVLAD
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model=NetVLAD({'whiten':True,'model_name':'VGG16-NetVLAD-Pitts30K'}).eval()
    arr=np.load(sys.stdin.buffer,allow_pickle=False)
    assert arr.dtype==np.uint8 and arr.shape==(6,480,640,3) and not sys.stdin.buffer.read(1)
    with torch.inference_mode():
        vectors=[]
        for sample in arr:
            tensor=torch.from_numpy(sample.astype('f4').transpose(2,0,1).copy()/255.)[None]
            vectors.append(model({'image':tensor})['global_descriptor'][0].numpy())
    np.save(sys.stdout.buffer,np.stack(vectors),allow_pickle=False)


def main():
    from .common import LIST, Q, R, REPO, publish, read, rgb, rows, sha
    ext=R/'external/vpr_d61b642'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ext/'hloc-src',text=True).strip()
    assert commit=='d61b6428484848b501c59c39b903a0fd9552b4bf'
    model=ext/'torch/hub/netvlad/VGG16-NetVLAD-Pitts30K.mat'
    assert sha(model)=='a67d9d897d3b7942f206478e3a22a4c4c9653172ae2447041d35f6cb278fdc67'
    output=R/'review/netvlad_001'
    output.mkdir(parents=True,exist_ok=True)
    images=[]
    reference=[]
    keys=[]
    qids=sorted(rows(LIST/'confirm_low.json'))
    gids=sorted(rows(LIST/'gallery_low.json'))
    for variant in ('V00','V11'):
        path=R/'room/dev_001/rank/NetVLAD'/variant
        meta=read(path/'ranks.json')
        with (path/'features/result').open('rb') as f:
            _,qf,gf=[np.load(f,allow_pickle=False) for _ in range(3)]
        ids=[('query',qids[0],qf[meta['opaque_q'].index(0)]),
             ('gallery',gids[0],gf[meta['opaque_g'].index(0)]),
             ('gallery',gids[37],gf[meta['opaque_g'].index(37)])]
        for role,name,vec in ids:
            images.append(rgb(Q if role=='query' else R/'room/gallery_001'/variant,name))
            reference.append(vec)
            keys.append([variant,role,name])
    source=REPO/'scripts/phase16/review/netvlad.py'
    env=REPO.parent/'s20_work/method_baselines/environments/p1_3dgs'
    cmd=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv','--dev','/dev',
         '--proc','/proc','--tmpfs','/tmp','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
         '--symlink','usr/lib64','/lib64','--symlink','usr/bin','/bin','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache',
         '--ro-bind',str(source),'/code/worker.py','--ro-bind',str(env),'/opt/python',
         '--ro-bind',str(ext/'hloc-src/hloc'),'/deps/hloc','--ro-bind',str(model),'/model/hub/netvlad/'+model.name,
         '--setenv','TORCH_HOME','/model','--setenv','PYTHONPATH','/deps','--setenv','PYTHONNOUSERSITE','1',
         '--setenv','HOME','/tmp','--setenv','PATH','/usr/bin:/bin','--setenv','OPENBLAS_NUM_THREADS','1',
         '--setenv','OMP_NUM_THREADS','4','--setenv','MKL_NUM_THREADS','4',
         '--chdir','/code','--','/opt/python/bin/python','-B','/code/worker.py','--worker']
    np.save(output/'input.npy',np.stack(images))
    with (output/'input.npy').open('rb') as f,(output/'vectors.npy').open('wb') as out:
        subprocess.run(cmd,stdin=f,stdout=out,check=True)
    vectors=np.load(output/'vectors.npy',allow_pickle=False)
    assert vectors.shape==(6,4096) and np.array_equal(vectors,np.stack(reference))
    publish('netvlad',dict(reference=keys,dimensions=4096,max_abs_error=0,
                           source_commit=commit,checkpoint_sha256=sha(model),vectors_sha256=sha(output/'vectors.npy')))


if __name__=='__main__':
    if '--worker' in sys.argv:
        worker()
    else:
        main()
