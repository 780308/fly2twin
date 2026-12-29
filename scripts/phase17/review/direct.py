"""Adapt a completed deployed run to the isolated independent reviewer. The operator supplies released cases."""
import argparse
from pathlib import Path
from functools import lru_cache
from .commons import read, save, sha
from .crosscheck import cache_json, checked, get_fits
from .plans import verify
from .source import E, R17, WORK, prepare


@lru_cache(maxsize=8)
def certified(path):
    doc=read(path.with_suffix('.launch.json'))
    assert doc['status']=='complete' and doc['exit']==0 and doc['parents']['parameters']['research'] is True
    for f in ('rank.receipt.json','rank/ranks.json','rank/features/result','pool/candidates.json',
              'pool/pnp/support.jsonl.gz','visual/features.json','decisions.json','blind.json'):
        assert sha(path/f)==doc['products'][f],f
    return doc


def export(destination, rows):
    destination.mkdir(exist_ok=True)
    raw=destination/'fit_input'
    raw.mkdir()
    mapping=[]
    for row in rows:
        original=R17/'deploy'/row['run']
        doc=certified(original)
        mounts=doc['mounts']
        parent=doc['parents']['data']
        rgb_paths=[Path(v) for k,v in mounts.items() if k.startswith('/input/query/rgb/')]
        assert {p.parent for p in rgb_paths} == {rgb_paths[0].parent}
        config=dict(rank=original/'rank',pair_root=original,query=rgb_paths[0].parent.parent,
                    gallery=Path(mounts['/input/local/manifest.json']).parent,camera=Path(mounts['/input/cameras.json']),
                    scene=Path(mounts['/input/scene/survey_visual.usdc']).parent)
        lock={str(Path(p).relative_to(WORK)):parent[k] for k,p in mounts.items()}
        for tool in row.get('tools',['X']):
            for item in ['rank.receipt.json',tool+'/match.receipt.json']:
                lock[str((original/item).relative_to(WORK))]=doc['products'][item]
            # For a renamed query root, use precisely the authorized PNG directory.
            assert config['query']/'rgb'==rgb_paths[0].parent
            selected=prepare(config,sorted(set(row['queries'])),tool,raw,lock,len(mapping))
            tag=doc['parents']['parameters']['descriptor']+'_'+doc['parents']['parameters']['variant']+'_'+tool
            for case in selected:
                mapping.append(dict(batch=row['batch'],tag=tag,production=row['run'],**case))
    save(destination/'mapping.json',mapping)


def compare(name):
    origin=read(E/'review'/(name+'.json'))['cases']
    location={i['packet'][:-4]:i['production'] for i in read(R17/'review'/name/'mapping.json')}
    tau=read(E/'tau.json')['tau']
    evidence=[]
    for case in origin:
        root=R17/'deploy'/location[case['case']]
        doc=certified(root)
        q,tag=case['q'],case['tag']
        fit=cache_json(root/'pool/candidates.json')[tag][q]
        features=cache_json(root/'visual/features.json')[tag][q]
        counts,err=checked(fit,get_fits(root/'pool/pnp/support.jsonl.gz'),features,case,case['batch'],tag)
        policy=cache_json(root/'decisions.json')[tag][q]['plans']
        status=verify(case,policy,tau)
        evidence.append(dict(batch=case['batch'],q=q,tag=tag,production=location[case['case']],counts=counts,
                             max_error=err, B_held=status, parent=sha(root.with_suffix('.launch.json'))))
    save(E/'review'/(name+'_comparison.json'),evidence)
    print(len(evidence),'cases checked')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--spec',type=Path)
    parser.add_argument('--compare',action='store_true')
    args=parser.parse_args()
    if args.compare:
        compare(args.name)
    else:
        export(R17/'review'/args.name,read(args.spec))
