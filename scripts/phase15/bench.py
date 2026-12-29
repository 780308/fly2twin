"""Run independent rank, RGB match, solve and post-seal score jobs, with checked restart."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.phase12.runtime import (REPO, DEFAULT, config, now, read, write, files, sha,
                                     revision, fingerprint, storage)
from scripts.phase12.runner import lock
from .intake import old, REF
from .replay import rankings, matches, solve

ROOT=REPO.parent/'fly2twin_work/phase15_task_real2sim'
ICL=ROOT.parent/'phase14_robot_view/icl/main_001'
PAPER=REPO/'study/phase15'
SOURCES=Path(__file__).parent
TOOLS=('SIFT','X')
ARMS=('H','M90','M36','W')
BUDGET=('M36','G36','T36','R36_13','R36_37','R36_73')


def folder_hash(path):
    if path.is_file():
        return sha(path)
    return fingerprint(files(path))


def stage(root,name,parents,modules,execute,verify=False):
    out=root/name
    state=root/'receipts'/f'{name}.json'
    ids={str(p):folder_hash(p) for p in parents}
    code={m:sha(SOURCES/m) for m in modules}
    identity=fingerprint(dict(inputs=ids,code=code,protocol=sha(PAPER/'protocol.md'),name=name))
    if state.exists():
        prev=read(state)
        if prev['identity']!=identity:
            raise ValueError(f'Changed {name} inputs or implementation. Use a new run.')
        if prev['status']=='complete':
            if prev['files']!=files(out):
                raise ValueError(f'Changed {name} product')
            print('VERIFIED',name,flush=True)
            return out
    if verify:
        raise RuntimeError('Unfinished '+name)
    if out.exists():
        saved=root/'failed'/str(time.time_ns())/name
        saved.parent.mkdir(parents=True)
        out.rename(saved)
        if state.exists():
            state.rename(saved.with_suffix('.receipt.json'))
    out.mkdir(parents=True)
    rec=dict(name=name,identity=identity,inputs=ids,code=code,pid=os.getpid(),status='running',
             started=now(),git=revision(),free_gib=storage(config(DEFAULT),root))
    write(state,rec)
    t=time.monotonic()
    print(now(),'START',name,flush=True)
    try:
        execute(out)
        output=files(out)
        rec.update(files=output,bytes=sum((out/p).stat().st_size for p in output),
                   digest=fingerprint(output),status='complete')
    except BaseException as exc:
        rec.update(error=repr(exc),status='failed')
        raise
    finally:
        rec.update(seconds=time.monotonic()-t,ended=now())
        write(state,rec)
        print(now(),rec['status'],name,round(rec['seconds'],2),flush=True)
    return out


def candidates(ranks):
    return {q:v[:5] for q,v in ranks.items()}


def frozen(split):
    pairs=read(PAPER/'evidence/locks/frozen_pairs.json')[split]
    ret={}
    for q,k,g in pairs:
        ret.setdefault(q,[]).append(g)
        assert len(ret[q])==k
    assert len(ret)==40 and all(len(v)==5 for v in ret.values())
    return ret


def library(asset,history,build):
    if history:
        return ICL/'observe/dev'/('C_M90' if asset=='C' else 'A_'+asset)/'gallery'
    return build/'observe'/asset/'gallery'


def room_inventory(control,lists,query,world,build,arms):
    """Check the grants without decoding query poses, ground truth or reference depth."""
    if sha(lists/'lock.json')!=control['room_lock_sha256']:
        raise ValueError('The room pose inventory changed')
    hashes=read(lists/'lock.json')['files']
    for name in ('confirm.json','confirm_low.json','confirm_high.json','gallery_low.json'):
        if sha(lists/name)!=hashes[name]:
            raise ValueError('Different room request: '+name)
    for role,path in [('confirm',query),('gallery_low',world)]:
        receipt=read(ROOT/'room/release_001'/(role+'.json'))
        if receipt['status']!='complete' or sha(path/'manifest.json')!=receipt['manifest_sha256']:
            raise ValueError('Released frame manifest changed: '+role)
    for arm in arms:
        if arm=='W':
            continue
        gallery=library(arm,False,build)
        doc=read(gallery/'manifest.json')
        if (doc['requests_sha256']!=hashes['gallery_low.json'] or doc['asset']!='A_'+arm
                or doc['scene']!=control['scene'] or doc['total']!=96 or doc['errors']):
            raise ValueError('Inconsistent gallery: '+arm)


def benchmark(args):
    scene,split,phase=args.scene,args.split,args.phase
    if scene not in ('room','icl') or split not in ('dev','confirm'):
        raise ValueError('Unknown geometry or split')
    base=ROOT/scene
    root=base/args.run/split
    history=scene=='icl' and phase in ('regress','diagnose','gaussian')
    if scene=='icl':
        lists=REF/'lists'
        query=ICL/'capture'/split/'data'
        world=ICL/'capture/gallery_low/data'
    else:
        assert split=='confirm' and phase in ('confirm','repeat')
        lists=base/'prep_001/lists'
        query=base/args.capture/'confirm'
        world=base/args.capture/'gallery_low'
    base_build=base/args.build
    if phase=='regress':
        arms=['H','M90']
    elif phase in ('diagnose','confirm'):
        arms=list(ARMS)
    elif phase=='select':
        arms=list(BUDGET)
    elif phase=='repeat':
        arms=['M90']
    elif phase=='gaussian':
        arms=[]
    else:
        raise ValueError(phase)
    if args.expand and phase=='confirm':
        arms.extend(BUDGET[1:])
    if args.expand and phase=='repeat':
        arms.extend(('G36','T36'))
    if phase in ('select','confirm','repeat'):
        assert args.primary==read(PAPER/'evidence/locks/primary.json')['selected']
    if scene=='room':
        control=read(PAPER/'evidence/locks/confirmation.json')
        assert args.expand==control['expand']
        room_inventory(control,lists,query,world,base_build,arms)
    gp=lists/'gallery_low.json'
    rd={}
    def lib(a):
        return world if a=='W' else library(a,history,base_build)
    def run(*a):
        return stage(root,*a,verify=args.verify)
    for a in arms:
        bank=lib(a)
        d=run('rank/'+a,[query/'rgb',bank/'rgb',REPO/'scripts/phase13/blind.py'],
              ['anonymous.py','replay.py'],lambda out:rankings(out,query,bank))
        ranks=read(d/'ranks.json')['ranking']
        if history:
            previous={r['id']:r['ranking'].split() for r in old('ranks',split,'world' if a=='W' else 'A_'+a)}
            if previous!=ranks:
                write(root/('drift_'+a+'.json'),{k:[previous[k],v] for k,v in ranks.items() if previous[k]!=v})
                if candidates(previous)!=candidates(ranks):
                    raise ValueError('Top five changed for '+a)
        rd[a]=candidates(ranks)
    if scene=='icl':
        fixed=frozen(split)
        if 'M90' in rd:
            assert fixed==rd['M90']
    elif phase=='repeat':
        fixed=candidates(read(base/args.formal/split/'rank/M90/ranks.json')['ranking'])
    else:
        fixed=rd['M90']
    if not args.verify:
        write(root/'fixed.json',fixed)
    assert read(root/'fixed.json')==fixed
    jobs=[]
    def add(tag,asset,tool,order,depth,intervene=False):
        choices=fixed if order=='fixed' else rd[order]
        label=tag+'_'+tool
        jobs.append(dict(label=label,asset=asset,tool=tool,order=order,depth=depth,intervene=intervene))
        if len(choices)!=40 or any(len(set(v))!=5 for v in choices.values()):
            raise ValueError('Missing or duplicate candidate')
        return choices
    if phase=='regress':
        for a in arms:
            add(a,a,'SIFT',a,a)
    elif phase=='gaussian':
        add('Cfix','C',args.primary,'fixed','M90')
    else:
        if phase in ('diagnose','confirm','repeat'):
            for tool in TOOLS:
                if phase=='repeat' and tool!='X':
                    continue
                add('Wfix','W',tool,'fixed','M90',True)
                add('M90','M90',tool,'fixed','M90',True)
        for a in arms:
            if a=='M90':
                continue
            for tool in (TOOLS if a in ARMS and phase!='select' else (args.primary,)):
                add(a,a,tool,a,a)
            if a in ('M36','T36','G36') and phase in ('select','confirm','repeat'):
                add(a+'fix',a,args.primary,'fixed',a)

    # Stop after all two-dimensional pairs before handing anything to the depth worker.
    for j in jobs:
        label=j['label']
        asset=lib(j['asset'])
        choice=fixed if j['order']=='fixed' else rd[j['order']]
        path=(root/'fixed.json' if j['order']=='fixed' or j['asset']=='M90'
              else root/'rank'/j['order']/'ranks.json')
        parents=[query/'rgb',asset/'rgb',path,REPO/'scripts/phase14/localize/pnp.py']
        if j['tool']=='X':
            parents.extend([ROOT/'tools/loftr/loftr_indoor.ckpt',ROOT/'tools/kornia/kornia/feature/loftr'])
        run('match/'+label,parents,['anonymous.py','replay.py','pixels.py'],
            lambda out:matches(out,j['tool'],query,asset,choice))
    for j in jobs:
        label=j['label']
        match=root/'match'/label
        bank=lib(j['depth'])
        parents=[match/'index.json',match/'matches.npz',gp,bank/'z',REPO/'scripts/phase14/localize/pnp.py']
        diag=j['intervene']
        if diag:
            parents.append(world/'z')
        solution=run(('intervene/' if diag else 'solve/')+label,parents,
                     ['anonymous.py','replay.py','solve.py'],
                     lambda out:solve(out,match,gp,bank,world if diag else None))
        j.update(solution=str(solution),match=str(match))
    # No query pose or reference z opened in the ranking / matching / solving code above.
    manifest=root/f'{phase}_jobs.json'
    record=dict(scene=scene,split=split,run=args.run,phase=phase,jobs=jobs,lists=str(lists),
                query=str(query),world=str(world),formal=args.formal,build=args.build,primary=args.primary)
    if not args.verify:
        write(manifest,record)
    if record!=read(manifest):
        raise ValueError('Changed scoring plan')
    if args.infer_only:
        return
    cmd=[sys.executable,'-B','-m','scripts.phase15.judge',str(manifest)]
    if args.verify:
        cmd.append('--verify')
    subprocess.run(cmd,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['regress','diagnose','select','confirm','repeat','gaussian'])
    p.add_argument('--scene',choices=['icl','room'],default='icl')
    p.add_argument('--split',choices=['dev','confirm'],required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--build',default='build_001')
    p.add_argument('--capture',default='prep_001/capture_001')
    p.add_argument('--formal',default='formal_001')
    p.add_argument('--primary',choices=TOOLS)
    p.add_argument('--expand',action='store_true')
    p.add_argument('--infer-only',action='store_true')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    assert Path(args.run).name==args.run and args.run not in ('','.','..')
    for f,h in read(PAPER/'evidence/locks/development.json')['files'].items():
        if sha(REPO/f)!=h:
            raise RuntimeError('Developer lock mismatch: '+f)
    with lock(ROOT/args.scene/(args.run+'.lock')):
        benchmark(args)


if __name__=='__main__':
    main()
