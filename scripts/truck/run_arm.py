"""Run a registered Truck/S20 appearance experiment from a completed fusion directory."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from recon.io.common import digest


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('arm');ap.add_argument('method');ap.add_argument('run_id')
    ap.add_argument('--video',action='store_true');ap.add_argument('--surface',action='store_true')
    ap.add_argument('--lpips',action='store_true');a=ap.parse_args()
    if any('/' in v or not v or v in ('.','..') for v in [a.arm,a.method,a.run_id]):raise ValueError('Use plain experiment names')
    parent=Path(os.environ['FLY2TWIN_WORK']);truck=parent/'truck';prep=parent/'data/prepared'/a.arm
    fusion=truck/a.arm/'fuse'/a.method;run=truck/'runs'/a.run_id;run.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((Path(__file__).resolve().parents[2]/'configs/truck/appearance-15000.json').read_text())
    width,steps=(512,2000) if a.arm=='F' else (cfg['width'],cfg['plan']['steps'])
    source=json.loads((fusion/'report.json').read_text())['method']
    gpu_lock=parent/'environment/continuation/gpu.lock'
    @contextlib.contextmanager
    def gpu():
        with gpu_lock.open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX); yield
    def execute(log_file,argv,needs_gpu=False):
        with (gpu() if needs_gpu else contextlib.nullcontext()),(run/log_file).open('a') as out:
            print(' '.join(map(str,argv)),file=out,flush=True)
            subprocess.run(list(map(str,argv)),check=True,stdout=out,stderr=subprocess.STDOUT)
    def appearance(op,*extra):
        execute(op+'.log',[sys.executable,'-u','-m','scripts.truck.appearance',op,prep,fusion,run,*extra],True)
    # A second launch of this exact run waits until its owner finishes.
    with (run/'.arm.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (run/'train/final.pt').is_file():
            if (run/'train/identity.json').exists():raise ValueError('Interrupted training: choose a fresh run_id for the same frozen schedule')
            appearance('train','--source',source,'--steps',steps,'--width',width,'--seed-cap',cfg['initial_seed_cap'])
        identity=json.loads((run/'train/identity.json').read_text())
        if (identity['schedule']['steps']!=steps or identity['width']!=width or identity['initial_sha256']!=digest(fusion/'initial.npz')
                or identity['cameras_sha256']!=digest(prep/'cameras.npz') or identity['selection_sha256']!=digest(prep/'selection.json')):
            raise ValueError('Run directory has a different identity; choose a fresh run_id')
        if not (run/'evaluation/final/summary.json').exists():appearance('export')
        if not (run/'evaluation/ply/reload.json').exists():appearance('reload')
        if a.lpips and not (run/'evaluation/ply/lpips.json').exists():
            execute('lpips.log',[sys.executable,'-m','scripts.truck.saved_lpips',run],True)
        if not (run/'export/scene-web.json').exists():
            execute('web.log',[sys.executable,'-m','viewer.tools.prepare_web','--scene',run/'export/scene.json'])
        if a.video and not (run/'video/report.json').exists():
            extra=['--pts'] if a.arm in ('C','F') else []
            execute('video.log',[sys.executable,'-m','scripts.truck.walkthrough',run,*extra],True)
        if a.surface and not (run/'surface/asset.json').exists():
            pg=parent.parent/'s20_work/method_baselines/environments/pgsr_r0/bin/python'
            execute('surface.log',[pg,'-m','scripts.truck.surface_asset',run])
    print(run,flush=True)

if __name__=='__main__': main()
