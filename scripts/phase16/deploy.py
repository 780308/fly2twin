"""From an exported scene and raw RGB to a blind pose. No offline candidate inputs."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from scripts.phase12.runtime import DEFAULT, REPO, read, write, sha, files, revision, now, storage
from .freeze import R, D, LOCK, F
from .gallery import manifest_rows,scene_names
from .transport import dependencies
from .ranking import retrieve
from .decision import top
from .pairs import infer
from .series import register


def namespace():
    return ['bwrap','--unshare-all','--new-session','--die-with-parent','--clearenv',
            '--proc','/proc','--tmpfs','/tmp','--dir','/run','--dev','/dev',
            '--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64']


def ro_bind(cmd,src,dst=None):
    cmd.extend(['--ro-bind',str(src),str(dst or src)])


def software(cmd):
    cfg=read(DEFAULT)
    for source in ('/usr','/etc/ld.so.cache',Path(sys.prefix),Path(sys.base_prefix),
                   (REPO/cfg['usd']).resolve()):
        ro_bind(cmd,source)
    for source in ('scripts','recon','recon_core'):
        base=REPO/source
        for f in sorted(base.rglob('*.py')):
            if any(t in f.parts for t in ('tests','review','__pycache__')):
                continue
            ro_bind(cmd,f)
    ro_bind(cmd,DEFAULT)
    env=dict(HOME='/tmp',PATH='/usr/bin:/bin',LC_ALL='C.UTF-8',PYTHONNOUSERSITE='1',
             PYTHONPATH=str(REPO)+':'+str((REPO/cfg['usd']).resolve()),CUDA_VISIBLE_DEVICES='',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4',NUMEXPR_NUM_THREADS='1',
             PXR_WORK_THREAD_LIMIT='4')
    for key,value in env.items():
        cmd+=['--setenv',key,value]


def data_inputs(scene,local,cameras):
    doc=read(local/'manifest.json')
    rows=manifest_rows(doc,96)
    inputs={'/input/cameras.json':cameras,'/input/local/manifest.json':local/'manifest.json'}
    for name in sorted(scene_names(doc)):
        inputs['/input/scene/'+name]=scene/name
    for key in rows:
        for k,ext in [('rgb','.png'),('z','.npy')]:
            inputs[f'/input/local/{k}/{key}{ext}']=local/k/(key+ext)
    return inputs


def protect(inputs):
    if any(not p.is_file() or p.is_symlink() for p in inputs.values()):
        raise ValueError('Only regular input files can be authorized')
    return {k:sha(p) for k,p in inputs.items()}


def render(out):
    """A second namespace removes even the supplied query, descriptors and GPU."""
    inputs=data_inputs(Path('/input/scene'),Path('/input/local'),Path('/input/cameras.json'))
    cmd=namespace()
    software(cmd)
    for dest,src in inputs.items():
        ro_bind(cmd,src,dest)
    out.mkdir()
    cmd+=['--bind',str(out),'/output','--chdir',str(REPO),'--',
          'strace','-f','-qq','-z','-yy','-s','1024','-e','trace=open,openat,openat2',
          '-o','/output/opens',sys.executable,'-B','-m','scripts.phase16.gallery','--worker',
          '--scene','/input/scene','--local','/input/local','--cameras','/input/cameras.json','--out','/output']
    t=perf_counter()
    subprocess.run(cmd,check=True)
    opened=opened_data(out/'opens')
    if set(opened)!=set(inputs):
        raise ValueError('Unexpected generation reads')
    write(out/'sandbox.json',dict(files=protect(inputs),read=opened,wall_s=perf_counter()-t,trace=sha(out/'opens')))


def opened_data(trace):
    pattern=re.compile(r'= \d+<(/input/[^>]+)>$')
    with trace.open(errors='replace') as f:
        return sorted({m[1] for line in f if (m:=pattern.search(line.strip())) and 'O_DIRECTORY' not in line})


def run(args):
    root=R/args.scene_id/args.run
    t=perf_counter()
    render(root/'gallery')
    status=read(root/'gallery/receipt.json')
    local=Path('/input/local')
    q=Path('/input/query')
    rank=retrieve(root/'rank',q,root/'gallery'/args.variant,args.descriptor,args.variant,
                  eligibility=status['candidate_gallery_ids'])
    ranked=top(read(rank/'ranks.json')['ranking'])
    pairs=[(key,g) for key in sorted(ranked) for g in ranked[key]]
    if len(pairs)!=200:
        raise ValueError('Expected 40 actual queries × 5')
    for tool in args.tools:
        solved=infer(root/tool,args.scene_id,args.split,q,local,'A',Path('/input/cameras.json'),tool,pairs)
        tag='_'.join([args.descriptor,args.variant,'A',tool])
        register(root,tag,args.scene_id,args.split,'A',tool,rank,[solved],root/'choice'/tag,False)
    write(root/'blind.json',dict(ended=now(),series=files(root/'series'),total_wall_s=perf_counter()-t,
                                    camera_sha=sha(Path('/input/cameras.json')),query_n=len(ranked)))


def launch(args):
    if not re.fullmatch(r'[a-zA-Z0-9_]+',args.run):
        raise ValueError('Use a new alphanumeric run ID')
    cfg=read(DEFAULT)
    root=R/args.scene_id/args.run
    root.mkdir(parents=True,exist_ok=False)
    storage(cfg,root)
    inputs=data_inputs(args.scene,args.local,args.cameras)
    inputs.update({'/input/query/rgb/'+f.name:f for f in sorted(args.query.glob('*_h018.png'))})
    if len([p for p in inputs if p.startswith('/input/query/')])!=40:
        raise ValueError('Need 40 low-view RGB files')
    hashes=protect(inputs)
    cmd=namespace()
    software(cmd)
    for f in (D/'protocol.md',LOCK/'development.json'):
        ro_bind(cmd,f)
    for dst,src in inputs.items():
        ro_bind(cmd,src.resolve(),dst)
    for kind in (args.descriptor,*args.tools):
        model,external=dependencies(kind)
        if model:
            ro_bind(cmd,model)
        if kind=='NetVLAD':
            ro_bind(cmd,external/'hloc-src/hloc')
    if 'X' in args.tools:
        ro_bind(cmd,F/'tools/kornia')
        ro_bind(cmd,'/sys')
        for dev in ('/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools'):
            cmd+=['--dev-bind',dev,dev]
        mutex=R.parent/'.phase12-gpu0.lock'
        cmd+=['--bind',str(mutex),str(mutex)]
    git=revision()
    cmd+=['--setenv','SCENE_CODE_REV',git['head'],'--bind',str(root),str(root),
          '--chdir',str(REPO),'--','strace','-qq','-z','-yy','-s','1024','-e','trace=open,openat,openat2',
          '-o',str(root/'opens'),sys.executable,'-B','-m','scripts.phase16.deploy','--worker',
          '--run',args.run,'--scene-id',args.scene_id,'--split',args.split,
          '--variant',args.variant,'--descriptor',args.descriptor,'--tools',*args.tools]
    # Do not follow children with the outer tracer. Each worker has its own tracer.
    receipt=dict(git=git,started=now(),cli=sys.argv,data=hashes,mounts={k:str(p) for k,p in inputs.items()},
                 argv=cmd,software_sha=sha(Path(__file__)))
    # The parent's receipt is kept out of the sandbox.
    document=root.parent/(root.name+'.launch.json')
    write(document,receipt)
    p=subprocess.run(cmd)
    receipt.update(exit=p.returncode,ended=now())
    write(document,receipt)
    p.check_returncode()
    opened=opened_data(root/'opens')
    if set(opened)-set(inputs) or not all(k in opened for k in inputs if k.startswith('/input/query/')):
        raise ValueError('Unexpected deployment reads')
    receipt.update(opened=opened,trace=sha(root/'opens'),blind=sha(root/'blind.json'))
    write(document,receipt)
    print('BLIND',root,receipt['blind'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    for name in ('scene','local','cameras','query'):
        ap.add_argument('--'+name,type=Path)
    ap.add_argument('--scene-id',choices=('room','icl'),default='room')
    ap.add_argument('--split',choices=('dev','confirm'),default='dev')
    ap.add_argument('--run',required=True)
    ap.add_argument('--variant',choices=('V00','V10','V01','V11'),default='V00')
    ap.add_argument('--descriptor',choices=('AlexNet','NetVLAD'),default='AlexNet')
    ap.add_argument('--tools',nargs='+',choices=('X','SIFT'),default=['X'])
    args=ap.parse_args()
    if args.scene_id=='room' and args.split!='dev':
        raise ValueError('Use the locked one-shot pipeline for holdout data')
    if args.worker:
        run(args)
    else:
        if not all([args.scene,args.local,args.cameras,args.query]):
            ap.error('--scene, --local, --cameras and --query RGB directory are required')
        launch(args)


if __name__=='__main__':
    main()
