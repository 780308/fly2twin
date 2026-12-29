"""Read audited file accesses, acquisition counts, frozen inputs, wall clocks and resource costs."""
import argparse
from collections import defaultdict
from itertools import pairwise
import math
import re
from pathlib import Path

from scripts.phase12.runtime import files, fingerprint, read, sha, write
from .bench import ROOT, ICL, PAPER, BUDGET
from .tables import CASES,TRANSFER,table,rows


def size(p):
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())


def location(p):
    p=Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def scouts(output,acc):
    folder=ROOT/'icl/select_001'
    for kind in ('primary','replay_absent/run','replay_perturbed/run'):
        a=read(folder/kind/'audit.json')
        assert len(a['actually_opened'])==145 and a['returncode']==0
        for path,v in a['actually_opened'].items():
            assert sha(Path(v['host']))==v['sha256']
            acc['access'].append(dict(scene='icl',run='select_001',stage=kind,asset='shared',path=path,sha256=v['sha256']))
        acc['access_traces'].append(dict(scene='icl',run='select_001',stage=kind,asset='shared',
            file=location(a['trace']),sha256=sha(Path(a['trace'])),data_reads=145,exit=a['returncode']))
    write(output/'selector_input.json',read(folder/'primary/input.json'))


def prepare_room(acc):
    root=ROOT/'room/prep_001'
    for arm in ['pilot','calibration','H','M36','M90','gallery_low','confirm']:
        p=root/arm if arm in ('pilot','calibration') else root/'capture_001'/arm
        manifest=p/'manifest.json'
        m=read(manifest)
        assert m['status']=='PASS' and m['role']==arm
        time=m['seconds']
        if p.parent!=root:
            release=read(ROOT/'room/release_001'/(arm+'.json'))
            assert release['manifest_sha256']==sha(manifest) and release['status']=='complete'
            time=release['seconds']
            trace=Path(release['trace'])
            assert sha(trace)==release['trace_sha256']
            acc['access_traces'].append(dict(scene='room',run='release_001',stage='capture',asset=arm,
                file=location(trace),sha256=sha(trace),data_reads=len(release['reads']),exit=release['exit']))
            for s in release['reads']:
                acc['access'].append(dict(scene='room',run='release_001',stage='capture',asset=arm,
                                          path=location(root/s),sha256=sha(root/s)))
        acc['capture'].append(dict(scene='room',run='prep_001',asset=arm,total=len(m['frames']),
            reused=m['reused_pilot'],new=len(m['frames'])-m['reused_pilot'],render_s=m['seconds'],wall_s=time,
            rss_kib=m['peak_rss_kib'],bytes=size(p),file=location(manifest),sha256=sha(manifest)))


def construction(scene,run,arm,acc):
    hist=run=='main_001'
    folder=ICL if hist else ROOT/scene/run
    base=dict(scene=scene,run=run,asset=arm)
    raw=folder/'inputs'/arm if scene=='icl' else ROOT/'room/prep_001/capture_001'/arm
    audit=read(folder/'build'/arm/'audit.json')
    reopen=read(folder/'validate'/arm/'reopen.json')
    assert reopen['status']=='PASS' and reopen['group']==arm
    rig=read(ICL/'rig/rig.json')
    if scene=='icl':
        for k,r in [('physics','physics'),('trajectory','trajectory'),('motion','motion_sha256'),('world','registration_sha256')]:
            assert reopen[k]==rig[r]
        assert reopen['physical_prims']>0 and reopen['rig_sha256']==sha(ICL/'rig/rig.json')
    else:
        assert reopen['physical_prims']==0 and reopen['scene']=='kings_hall'
    model=folder/'build'/arm
    assert sha(model/'survey/registered_rgbd_tsdf.ply')==reopen['model']
    assert sha(model/'layout/rgb.png')==reopen['atlas']
    pick=rows(model/'sources.csv')
    obs=rows(model/'survey/contributions.csv')
    assert len(pick)==len({s['id'] for s in pick})==102==reopen['slots']==audit['atlas_slots']
    assert len(obs)==len({s['id'] for s in obs})==362
    assert audit['input_sha256']==sha(raw/'manifest.json')
    frames=read(raw/'manifest.json')['frames']
    assert [f['id'] for f in frames]==[r['id'] for r in obs]
    by_id={s['id']:s for s in pick}
    assert set(by_id)<={r['id'] for r in obs}
    scouts=set()
    if not hist:
        if scene=='icl':
            scouts={r['id'] for r in read(ROOT/'icl/select_001/primary/input.json')['scouts']}
        else:
            scouts=set(read(PAPER/'room/lists/scouts.json')['scouts'])
    order=sorted(frames,key=lambda f:f['id'] not in scouts)
    positions={r['id']:i+1 for i,r in enumerate(order)}
    if not hist:
        assert len(scouts)==72 and set(positions)>=scouts
        want=read(PAPER/('room/groups_frozen.json' if scene=='room' else 'evidence/selection/icl/groups.json'))
        assert [r['id'] for r in frames]==want[arm]
    switches=sum(a['height_m']!=b['height_m'] for a,b in pairwise(order))
    distance=sum(math.dist(a['base_xy_m'],b['base_xy_m']) for a,b in pairwise(order))
    for f,c in zip(frames,obs,strict=True):
        selected=by_id.get(c['id'],{})
        acc['contributions'].append(dict(**base,**c,order=positions[c['id']],pilot=int(c['id'] in scouts),
            rgb=f['sha256']['rgb'],depth=f['sha256']['depth'],slot=selected.get('slot'),
            area_m2=selected.get('assigned_area_m2'),triangles=selected.get('triangles')))
    stages={}
    steps=['build','package','validate','observe','quality']
    if scene=='icl':
        steps.insert(0,'inputs')
    if hist:
        steps=['build','package','validate','observe/dev']
    for stage in steps:
        part='A_'+arm if stage=='observe/dev' else arm
        s=folder/'_state'/stage/(part+'.json')
        rec=read(s)
        assert rec['status']=='complete' and not rec['exit']
        path=folder/stage/part
        log=folder/'_attempts'/rec['attempt']/stage/part
        if not hist:
            assert files(path)==rec['files']
            actual=read(log/'reads.json')
            assert rec['read_count']==len(actual)
            if stage=='build':
                expected={str(raw/m/(f['id']+'.png')) for f in frames for m in ['rgb','depth']}
                assert set(actual)==expected|{str(raw/'manifest.json')}
            for entry in actual:
                acc['access'].append(dict(**base,stage=stage,path=location(entry),sha256=sha(Path(entry))))
            acc['access_traces'].append(dict(**base,stage=stage,file=location(log/'open.trace'),
                  sha256=sha(log/'open.trace'),data_reads=len(actual),exit=rec['exit']))
        stages[stage]=rec
        acc['stages'].append(dict(**base,stage=stage,version=rec['source']['head'],started=rec['start'],
             ended=rec['end'],seconds=rec['seconds'],rss_kib=rec['peak_rss_kib'],bytes=size(path),
             exit=rec['exit'],identity=rec['identity'],product=rec['product'],parent_digest=fingerprint(rec['parents']),
             path=location(s),sha256=sha(s)))
    pre=stages['build']
    stats=read(folder/('observe/dev/A_'+arm if hist else 'observe/'+arm)/'stats.json')
    acc['builds'].append(dict(**base,version=pre['source']['head'],input_frames=audit['input_frames'],
         effective_frames=audit['effective_frames'],zero_ids=' '.join(c['id'] for c in obs if not int(c['integrated'])),
         valid_pixels=audit['valid_pixels'],integrated_pixels=audit['effective_pixels'],
         slots=audit['atlas_slots'],low_slots=audit['low_slots'],low_area_m2=audit['low_area_m2'],
         area_m2=audit['total_m2'],assigned_m2=audit['assigned_m2'],triangles=audit['geometry']['triangles'],
         height_switches=switches,straight_xy_m=distance,order='archived station order' if hist else '72 pilots then rest',
         build_s=pre['seconds'],package_s=stages['package']['seconds'],validate_s=stages['validate']['seconds'],
         cold_load_s=reopen['load_s'],cold_first_s=reopen['first_s'],observe_load_s=stats['load_s'],
         observe_first_s=stats['first_s'],render_n=stats['n'],empty=stats['empty'],errors=stats['errors'],
         rss_kib=max(s['peak_rss_kib'] for s in stages.values()),asset_bytes=size(folder/'package'/arm),
         input_manifest=audit['input_sha256'],mesh=reopen['model'],atlas=reopen['atlas'],layout=reopen['layout'],
         reopen_sha=sha(folder/'validate'/arm/'reopen.json'),physics=reopen.get('physics'),
         trajectory=reopen.get('trajectory'),world=reopen.get('world'),motion=reopen.get('motion'),
         rig=reopen.get('rig_sha256'),physical_prims=reopen['physical_prims']))


def workers(key,acc):
    scene,run,split,phase=key
    folder=ROOT/scene/run/split
    pattern=re.compile(r' = \d+<(/[^>]+)>$')
    for path in sorted((folder/'receipts').rglob('*.json')):
        r=read(path)
        assert r['status']=='complete'
        parts=Path(r['name']).parts
        stage,tag=parts[0],parts[-1]
        where=folder/r['name']
        if stage=='scored':
            continue
        info=dict(scene=scene,run=run,split=split,asset=tag,stage=stage,version=r['git']['head'])
        worker=where/{'match':'pixels','rank':'rank','intervene':'pnp','solve':'pnp'}[stage]
        trace=worker/'opens'
        audit=read(worker/'audit.json')
        assert sha(worker/'result')==audit['sha256'] and audit['exit']==0
        reads=set()
        for line in trace.read_text(errors='replace').splitlines():
            m=pattern.search(line)
            if m and 'O_WRONLY' not in line and 'O_DIRECTORY' not in line:
                reads.add(m.group(1))
        forbidden=[x for x in reads if x.startswith(('/home/','/input/','/pilots/','/mnt/','/workspace/')) or
                   x.endswith(('.png','.exr','.npy','.npz','.jpg','.glb','.usda','.ply'))]
        assert not forbidden, (path,forbidden)
        sources=sorted(x for x in reads if x.startswith(('/code/','/model/')))
        rss=int(re.search(r'Maximum resident set size .+?:\s+(\d+)',(worker/'time').read_text()).group(1))
        acc['workers'].append(dict(**info,kind=audit['kind'],started=audit['started'],ended=audit['ended'],
            stage_s=r['seconds'],worker_s=audit['seconds'],rss_kib=rss,bytes=r['bytes'],model=audit.get('model'),
            input_sha256=audit['input_sha256'],input_bytes=audit['input_bytes'],shapes=audit['shapes'],
            output_sha256=audit['sha256'],free_gpu_mib=(audit.get('gpu') or {}).get('free_mib'),
            trace=location(trace),trace_sha=sha(trace),exit=audit['exit'],unique_files=len(reads),
            opened_paths_sha=fingerprint(sorted(reads)),code_model=sources,opened_task_files=len(forbidden),
            identity=r['identity'],receipt=location(path),receipt_sha=sha(path)))


def main(out,icl_only=False,transfer=False):
    acc=defaultdict(list)
    scouts(out,acc)
    for a in ['H','M36','M90']:
        construction('icl','main_001',a,acc)
    for a in BUDGET:
        construction('icl','build_001',a,acc)
    if not icl_only:
        prepare_room(acc)
        for a in ['H','M36','M90']:
            construction('room','build_001',a,acc)
        construction('room','rebuild_001','M90',acc)
    for case in (CASES[:3] if icl_only else CASES)+([TRANSFER] if transfer else []):
        workers(case,acc)
    for key,values in sorted(acc.items()):
        print(key,len(values),flush=True)
        table(out/(key+('.csv.gz' if key in ('access','contributions') else '.csv')),values)
    rig=read(ICL/'rig/rig.json')
    write(out/'protection.json',dict(sha256=sha(ICL/'rig/rig.json'),source=str(ICL/'rig/rig.json'),
          original_inputs=files(ICL/'rig'),**{k:rig[k] for k in ['registration_sha256','world_from_global',
            'base_from_camera','motion_sha256','physics','trajectory','body_poses','contacts']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--icl-only',action='store_true')
    parser.add_argument('--transfer',action='store_true')
    main(**vars(parser.parse_args()))
