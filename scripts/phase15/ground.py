"""Dispatch read-traced CPU stages using the existing Phase XIV sandbox and receipts."""
import argparse
from pathlib import Path
import time

from scripts.phase12.runtime import DEFAULT,config,sha,read,REPO,write
from scripts.phase12.runner import lock
from scripts.phase14.jobs import Lab
from .bench import BUDGET,ROOT,ICL,PAPER


class Study(Lab):
    def __init__(self,scene,run,verify):
        self.cfg=config(DEFAULT)
        self.work=Path(self.cfg['work'])
        self.run=(ROOT/scene/run).resolve()
        if self.run.parent!=ROOT/scene:
            raise ValueError('Use a separate phase15 scene run')
        self.run.mkdir(exist_ok=True,parents=True)
        self.attempt=str(time.time_ns())
        self.verify=verify
        self.replayed,self.reused=[],[]
        self.scene=scene
        self.lists=REPO/'study/phase14/lists' if scene=='icl' else ROOT/'room/prep_001/lists'

    def construct(self,group,raw,sel):
        model=self.run/'build'/group
        if self.scene=='icl':
            pool=ICL/'capture/build/data'
            assert sha(sel/'groups.json')==read(sel/'seal.json')['products_sha256']['groups.json']
            assert sha(sel/'groups.json')==read(PAPER/'evidence/locks/icl_selection.json')['products_sha256']['groups.json']
            choices=read(sel/'groups.json')[group]
            files=[pool/'manifest.json',*[pool/mode/(k+'.png') for k in choices for mode in ('rgb','depth')]]
            refs=[self.lists/'build.json',sel/'groups.json']
            raw=self.run/'inputs'/group
            self.stage('inputs/'+group,['scripts.phase14.construct','deliver',pool,*refs,group,raw],[*files,*refs])
            self.stage('build/'+group,['scripts.phase14.construct','fuse',raw,model],[raw])
            pkg=self.stage('package/'+group,['scripts.phase14.package','mount',model,ICL/'rig',self.run/'package'/group],
                           [model,ICL/'rig'])/'scene'
            parents=[model,raw,pkg,ICL/'rig']
            self.stage('validate/'+group,['scripts.phase14.package','reopen',*parents,self.run/'validate'/group],parents)
        else:
            if [r['id'] for r in read(raw/'manifest.json')['frames']]!=read(sel)[group]:
                raise ValueError('Released room images do not match the committed group')
            self.stage('build/'+group,['scripts.phase15.room_build','fuse',raw,model],[raw])
            pkg=self.stage('package/'+group,['scripts.phase15.room_build','package',model,self.run/'package'/group],[model])/'scene'
            parents=[model,raw,pkg]
            self.stage('validate/'+group,['scripts.phase15.room_build','reopen',*parents,self.run/'validate'/group],parents)
        return pkg

    def observe(self,group):
        pkg=self.run/'package'/group/'scene'
        split='dev' if self.scene=='icl' else 'confirm'
        spec=self.lists/(split+'.json')
        gallery=self.lists/'gallery_low.json'
        name='observe/'+group
        cmd=['scripts.phase14.observe' if self.scene=='icl' else 'scripts.phase15.room_build',
             *([] if self.scene=='icl' else ['observe']),'--package',pkg,'--tag','A_'+group,
             '--out',self.run/name,'--requests','gallery',gallery,'--requests',split,spec]
        return self.stage(name,cmd,[pkg,spec,gallery]) / split

    def quality(self,group,observed,capture):
        name='quality/'+group
        split='dev' if self.scene=='icl' else 'confirm'
        spec=self.lists/(split+'.json')
        target=ICL/'capture/dev/data' if self.scene=='icl' else capture/'confirm'
        cmd=['scripts.phase14.quality' if self.scene=='icl' else 'scripts.phase15.room_quality',
             '--request',spec,'--target',target,'--candidate',observed,'--split',split,
             '--run-id',self.run.name,'--out',self.run/name]
        return self.stage(name,cmd,[spec,target,observed],metrics=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',choices=['icl','room'],required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--groups',nargs='+',required=True,choices=[*BUDGET,'H','M90'])
    parser.add_argument('--through',choices=['build','observe','quality'],default='quality')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--selection',default='select_001')
    parser.add_argument('--capture',default='prep_001/capture_001')
    args=parser.parse_args()
    lab=Study(args.scene,args.run,args.verify)
    scene=ROOT/args.scene
    capture=scene/args.capture
    selections=scene/args.selection
    if args.scene=='room':
        selections=PAPER/'room/groups_frozen.json'
        assert sha(selections)==read(PAPER/'evidence/locks/confirmation.json')['groups_sha256']
    with lock(lab.run/'.lock'):
        for group in args.groups:
            lab.construct(group,capture/group,selections)
            if args.through=='build':
                continue
            observed=lab.observe(group)
            if args.through=='quality':
                lab.quality(group,observed,capture)
    print('receipt',lab.attempt,'computed',len(lab.replayed),'verified',len(lab.reused),flush=True)


if __name__=='__main__':
    main()
