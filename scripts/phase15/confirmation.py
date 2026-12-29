"""Construct the second lock. This does not release the sensor or score any images."""
from pathlib import Path
import csv
import subprocess
import sys

from scripts.phase12.runtime import now, sha, write, read, REPO, revision
from .bench import BUDGET, ROOT, PAPER
from .decision import LOCK
from .expansion import decide

ROOM=PAPER/'room'
PREP=ROOT/'room/prep_001'


def quality():
    result={}
    for arm in BUDGET:
        p=ROOT/f'icl/build_001/quality/{arm}/frames.csv'
        with p.open() as f:
            rows=list(csv.DictReader(f))
        result[arm]=dict(sha256=sha(p))
        for h in (18,140):
            sample=[r for r in rows if int(r['height_cm'])==h]
            assert len(sample)==40 and all(r['status']!='ERROR' for r in sample)
            total=lambda k:sum(int(r[k]) for r in sample)
            result[arm][str(h)]=dict(reference=total('reference'),good20=total('good'),missing=total('missing'),
                                     q20=total('good')/total('reference'))
    return result


def freeze():
    if (LOCK/'confirmation.json').exists() or (PREP/'capture_001').exists():
        raise ValueError('No second freeze after lock or acquisition')
    assert read(LOCK/'expansion.json')['evidence']==decide()
    decision=decide()
    if decision['expand']:
        raise ValueError('Extended lists need to be frozen before an expanded study')
    room=read(PREP/'lists/lock.json')
    assert sha(PREP/'lists/lock.json')==sha(ROOM/'lock.json')
    assert read(ROOM/'geometry.json')['joint_gallery_coverage_n']>=32
    for name,digest in room['files'].items():
        p=ROOM/name if name=='geometry.json' else ROOM/'lists'/name
        assert sha(p)==sha(PREP/'lists'/name)==digest
    groups=read(ROOM/'lists/groups.json')
    scouts=set(read(ROOM/'lists/scouts.json')['scouts'])
    for name,n in [('H',0),('M36',36),('M90',90)]:
        ids=groups[name]
        assert len(ids)==362 and len({x[:4] for x in ids})==362 and len(scouts)==72 and scouts<=set(ids)
        assert sum(x.endswith('_h018') for x in ids)==n
    assert set(groups)=={'H','M36','M90'}
    gl=ROOM/'groups_frozen.json'
    write(gl,groups)
    assert sha(gl)==room['files']['groups.json']
    sources={}
    previous=read(LOCK/'development.json')
    for f,h in previous['files'].items():
        assert sha(REPO/f)==h
    names=['scripts/phase15/'+x+'.py' for x in (
        'anonymous','bench','intake','judge','geometry','pixels','replay','solve','room','room_build',
        'room_geometry','room_sensor','room_quality','release','ground','confirmation','expansion','decision')]
    names+=['scripts/'+f+'.py' for f in (
        'phase9/visual/input_data','phase10/display/layout','phase12/appearance','phase12/runtime',
        'phase12/runner','phase13/blind','phase13/inputs','phase13/mesh','phase13/onboard','phase13/survey',
        'phase14/jobs','phase14/poses','phase14/quality','phase14/construct','phase14/localize/pnp',
        'phase14/roster','phase14/sensor/scene')]
    names+=['scripts/phase12/server.json','study/phase15/protocol.md']
    names+=['study/phase15/evidence/locks/'+n+'.json' for n in ('development','primary','icl_selection','expansion')]
    for n in sorted(set(names)):
        subprocess.run(['git','diff','--quiet','HEAD','--',n],check=True)
        subprocess.run(['git','ls-files','--error-unmatch',n],check=True,stdout=subprocess.DEVNULL)
        sources[n]=sha(REPO/n)
    order=['H','M36','M90']
    commands=['release construction',
              'ground --scene room --run build_001 --groups H M36 M90 --through build',
              'release confirmation',
              'ground --scene room --run build_001 --groups H M36 M90',
              'bench confirm --scene room --split confirm --capture prep_001/capture_001 --run formal_001 --build build_001 --primary X',
              'ground --scene room --run rebuild_001 --groups M90',
              'bench repeat --scene room --split confirm --capture prep_001/capture_001 --run repeat_001 --build rebuild_001 --primary X']
    native='PYTHONPATH=../fly2twin_work/phase12_tum_real2sim_20261217/fixed/software/usd_python '
    cli='../s20_work/method_baselines/environments/pgsr_r0/bin/python -B -m scripts.phase15.'
    write(LOCK/'confirmation.json',dict(utc=now(),version=revision()['head'],scene=room['scene'],
          room_lock_sha256=sha(PREP/'lists/lock.json'),groups_sha256=sha(gl),pilot_sha256=sha(PREP/'pilot/manifest.json'),
          source_glb_sha256=room['glb_sha256'],files=room['files'],geometry=read(ROOM/'geometry.json')['budget'],
          pilot_seed=15072,strata_seeds=[15036,15090],preexisting=sorted(p.name for p in PREP.iterdir()),
          allowed=dict(construction={name:sha(gl) for name in order},
                       confirmation={k:room['files'][k+'.json'] for k in ['gallery_low','confirm']}),
          expand=decision['expand'],gates=[decision['criterion1'],decision['criterion2']],primary=decision['primary'],
          negative_results=dict(dev_T_minus_G=decision['T_minus_G'],sufficient_T_minus_G=
             decision['arms']['T36']['sufficient']-decision['arms']['G36']['sufficient'],
             W_minus_A=decision['W_minus_A_at_M90'],quality=quality()),
          first_ranking='formal_001/confirm/rank/M90/ranks.json',reference_world='opaque source first hit',
          arms=['H','M36','M90','W'],tool_pair=['SIFT','X'],effects=['E3-E4','E1-E2','E4-E2','E3-E1','(E4-E2)-(E3-E1)'],
          repeat='M90 complete rebuild and E3/E4 on original M90 top five',
          equipment=dict(cpu='Intel Core i9-14900K',gpu='NVIDIA RTX PRO 6000 Blackwell Workstation Edition',
                      memory_mib=97887,driver='580.142',python='3.11.16',numpy='1.26.4',opencv='4.11.0',
                      torch='2.7.0+cu128',torchvision='0.22.0+cu128',kornia='0.8.2',kornia_rs='0.1.14',open3d='0.19.0'),
          model_sha256=previous['weights'],sources=sources,
          commands=[(native if cmd.startswith('release') else '')+cli+cmd for cmd in commands]))
    print(sha(LOCK/'confirmation.json'),sha(gl))


if __name__=='__main__':
    freeze()
