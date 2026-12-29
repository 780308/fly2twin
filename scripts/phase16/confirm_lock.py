"""Pin the unopened camera roster, all intervention identities and one-shot commands."""
import argparse
import copy
from pathlib import Path
from scripts.phase12.runtime import REPO,read,write,files,sha,fingerprint
from .freeze import R,H,L,F,LOCK,D
from .authorize import AUTH,HOLDOUT,check_documents,expected
from .holdout_release import QUERY_IDS
from .ledger import files_for
from .pairs import NO_WEIGHTS
from .transport import WEIGHTS,dependencies
from .series import inspect_series


def make():
    old=read(LOCK/'development.json')
    labels=read(LOCK/'nomination.json')
    camera=R/'room/geometry_holdout_001'
    assert old['room']['reserved_geometry']==sha(camera/'poses.json')
    gs=old['room']['gallery']
    source=L.parent/'source/skokloster-castle.glb'
    a=F/'room/build_001/observe/M90/gallery'
    w=L.parent/'capture_001/gallery_low'
    local={t:{key:files_for(p,gs,key) for key in ('rgb','z')} for t,p in [('A',a),('W',w)]}
    rank_rgb={v:files_for(R/'room/gallery_001'/v,gs,'rgb') for v in ('V00','V10','V01','V11')}
    assert rank_rgb['V00']==local['A']['rgb']
    rank_rgb['W']=local['W']['rgb']
    models={k:sha(dependencies(k)[0]) for k in ('AlexNet','NetVLAD','X')}
    models['SIFT']=NO_WEIGHTS
    commands=(REPO/'scripts/phase16/confirm.sh').read_text()
    code=['scripts/phase16/'+m+'.py' for m in (
        '__init__','alex','authorize','choose','decision','freeze','full','gallery_sandbox','holdout_release',
        'ledger','lift','nominate','pairs','ranking','room_cases','room_rank','score','series','transport',
        'vpr','gallery','deploy','confirm_lock')]
    code+=['scripts/phase16/confirm.sh','scripts/phase12/server.json','scripts/phase12/runtime.py',
           'scripts/phase12/runner.py','scripts/phase12/stages.py','scripts/phase13/blind.py',
           'scripts/phase13/onboard.py','scripts/phase14/localize/pnp.py','scripts/phase14/sensor/scene.py']
    code+=['scripts/phase15/'+n+'.py' for n in ('geometry','room','room_sensor','room_geometry','pixels',
                                                'intake','solve','replay','anonymous')]
    code+=['study/phase16/protocol.md',*['study/phase16/evidence/locks/'+n+'.json'
             for n in ['inputs','development','nomination']]]
    hloc=dependencies('NetVLAD')[1]/'hloc-src/hloc'
    deps={}
    for name,folder in [('hloc',hloc),('kornia',F/'tools/kornia/kornia')]:
        deps[name]=fingerprint({str(f.relative_to(folder)):sha(f) for f in sorted(folder.rglob('*.py'))})
    spec=dict(run='confirm_001',ids=QUERY_IDS,series=expected(),gallery_ids=gs,models=models,dependency_code=deps,
              camera_sha=sha(L/'gallery_low.json'),rank_rgb=rank_rgb,local=local,primary=labels['primary'],
              reference=labels['reference'],extra=labels['extra'],development=sha(LOCK/'development.json'),
              nomination=sha(LOCK/'nomination.json'),command='bash scripts/phase16/confirm.sh new_001',
              procedure=commands.splitlines(),
              decision=dict(comparison='each against AlexNet V00 X, integer counts on all four segments',
                            holdout_minimum=2,segments_positive=3,guards=['strict nondecrease',
                            'wrong nonincrease','severe ID subset','positive development gain',
                            'gain strictly greater than max(abs(delta_base),abs(delta_method),abs(delta_contrast))'],
                            treatment='report each independently, ICL regression limits scope; never switch primary'),
              release=dict(role='new_queries_rgb',poses_sha256=sha(camera/'poses.json'),
                           geometry_sha256=sha(camera/'geometry.json'),source_sha256=sha(source),output=str(HOLDOUT),
                           sources={p:sha(REPO/p) for p in sorted(code)}))
    assert not list((camera/'rgb').glob('*'))
    return spec


def test_gate(spec):
    root=R/'room/dev_001'
    docs={tag:inspect_series(root/'series'/(tag+'.json')) for tag in expected()}
    spec=copy.deepcopy(spec)
    qs=read(LOCK/'development.json')['room']['query']
    qhash=files_for(L.parent/'capture_001/confirm',qs,'rgb')
    spec['ids']=qs
    check_documents(root,docs,spec,qhash,'dev')
    tag=expected()[0]
    for fault in ('missing condition','wrong ranking','z source','query'):
        copy_spec=copy.deepcopy(spec)
        mock=copy.deepcopy(docs)
        if fault=='missing condition':
            mock.pop(tag)
        if fault=='wrong ranking':
            mock[tag]['rank']=mock[expected()[-1]]['rank']
        if fault=='z source':
            copy_spec['local']['A']['z']=copy_spec['local']['W']['z']
        if fault=='query':
            copy_spec['ids']=QUERY_IDS
        try:
            check_documents(root,mock,copy_spec,qhash,'dev')
        except ValueError as exc:
            print('REJECT',fault,exc)
        else:
            raise RuntimeError('Gate accepted '+fault)
    print('PASS identical gate on 24 development conditions')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--test',action='store_true')
    args=ap.parse_args()
    spec=make()
    if args.test:
        return test_gate(spec)
    if AUTH.exists():
        if spec!=read(AUTH):
            raise ValueError('Do not alter holdout configuration')
    else:
        if HOLDOUT.exists() or (R/'room'/spec['run']).exists():
            raise ValueError('Holdout was not reserved')
        write(AUTH,spec)
    print('LOCK',sha(AUTH),spec['primary'],spec['extra'],len(spec['series']))


if __name__=='__main__':
    main()
