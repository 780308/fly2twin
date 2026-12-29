"""Calculate the predeclared decision from ICL dev after all six rebuilds."""
from collections import Counter
from pathlib import Path

from scripts.phase12.runtime import now, read, write, sha, revision
from .bench import BUDGET, ROOT
from .decision import HIST, LOCK

OLD=ROOT/'icl/select_001'
NEW=ROOT/'icl/acquisition_001/dev/scored/select'


def describe(path):
    rows=read(path)
    segments=sorted({r['segment'] for r in rows})
    assert len({r['id'] for r in rows})==len(rows)==40 and len(segments)==4
    def tally(sample):
        state=Counter(r['state'] for r in sample)
        assert set(state)<={'CORRECT','NO_POSE','WRONG'}
        return dict(correct=state['CORRECT'],wrong=state['WRONG'],no_pose=state['NO_POSE'],
                    sufficient=sum(r['enough'] for r in sample),strict=sum(r['strict'] for r in sample),
                    severe=sum(r['severe'] for r in sample))
    return dict(source=str(path.relative_to(ROOT)),sha256=sha(path),**tally(rows),segments={
        key:tally([r for r in rows if r['segment']==key]) for key in segments
    },wrong_ids=[r['id'] for r in rows if r['state']=='WRONG'])


def compare(left,right):
    def get(desc):
        return {r['id']:r for r in read(ROOT/desc['source'])}
    l,r=map(get,(left,right))
    assert l.keys()==r.keys()
    def diff(test):
        return [q for q in sorted(l) if test(l[q]) and not test(r[q])]
    return dict(delta_correct=left['correct']-right['correct'],delta_wrong=left['wrong']-right['wrong'],
                gains=diff(lambda s:s['state']=='CORRECT'),
                losses=compare_losses(l,r),new_wrong=diff(lambda s:s['state']=='WRONG'),
                gained_segments=sorted({l[q]['segment'] for q in diff(lambda s:s['state']=='CORRECT')}),
                more_sufficient=[s for s,d in left['segments'].items()
                                 if d['sufficient']>right['segments'][s]['sufficient']])


def compare_losses(l,r):
    return [q for q in sorted(l) if l[q]['state']!='CORRECT' and r[q]['state']=='CORRECT']


def guards():
    seal=read(OLD/'seal.json')
    assert seal==read(LOCK/'icl_selection.json')
    for path,digest in seal['products_sha256'].items():
        assert sha(OLD/path)==digest
    for key in ('absent','perturbed'):
        assert seal[key]['same_products'] and seal[key]['same_approved_pixels']
    opens=[]
    for folder in ('primary','replay_absent/run','replay_perturbed/run'):
        audit=read(OLD/folder/'audit.json')
        paths=audit['actually_opened']
        assert len(paths)==145 and audit['returncode']==0 and '/input/build.json' in paths
        cameras={Path(n).stem for n in paths if n.startswith('/pilots/rgb/') and n.endswith('_h140.png')}
        assert len(cameras)==72
        assert set(paths)=={'/input/build.json'}|{f'/pilots/{m}/{c}.png' for c in cameras for m in ('rgb','depth')}
        opens.append({k:v['sha256'] for k,v in paths.items()})
    assert opens[0]==opens[1]==opens[2]
    sites=read(OLD/'selected_sites.json')
    groups=read(OLD/'groups.json')
    for arm in BUDGET:
        assert len(set(sites[arm]))==36 and len(set(groups[arm]))==362
        assert cameras<=set(groups[arm])
        assert {i.split('_')[0] for i in groups[arm] if i.endswith('_h018')}==set(sites[arm])
    return len(set(sites['T36'])-set(sites['G36']))


def decide():
    tool=read(LOCK/'primary.json')['selected']
    assert tool=='X'
    changed=guards()
    scores={name:describe(NEW/f'{name}_{tool}/native.json') for name in (*BUDGET,'M36fix','G36fix','T36fix')}
    fixed={name:describe(HIST/f'{name}_{tool}/native.json') for name in ('Wfix','M90')}
    signal=compare(fixed['Wfix'],fixed['M90'])
    real=compare(scores['T36'],scores['G36'])
    common=compare(scores['T36fix'],scores['G36fix'])
    first=real['delta_correct']>0 and real['delta_wrong']<=0
    # A trace cannot supply a W-only gain in a segment with no W-only success.
    if len(signal['gained_segments'])>=2 and len(real['more_sufficient'])>=2:
        raise RuntimeError('Review matching traces before deciding criterion 2')
    return dict(scene='icl',split='dev',run='acquisition_001',primary=tool,denominator=40,
                selection_changed=changed,read_audits_passed=True,arms=scores,fixed_replay=fixed,
                T_minus_G=real,T_minus_G_at_M90=common,W_minus_A_at_M90=signal,
                criterion1=first,criterion2=False,
                expand=changed>0 and first)


if __name__=='__main__':
    result=decide()
    out=LOCK/'expansion.json'
    if out.exists():
        assert read(out)['evidence']==result
    else:
        write(out,dict(utc=now(),commit=revision()['head'],evidence=result))
    for arm,s in result['arms'].items():
        print(arm,*[s[k] for k in ('correct','wrong','strict','sufficient')])
    for k in ('T_minus_G','T_minus_G_at_M90','W_minus_A_at_M90','expand'):
        print(k,result[k])
