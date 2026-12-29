"""One-shot holdout gate. Check all blind products before touching query pose bytes."""
from pathlib import Path
import subprocess

from scripts.phase12.runtime import REPO,read,write,sha,now,fingerprint
from .freeze import F,L,R,LOCK
from .holdout_release import validate_output
from .ledger import verify
from .transport import dependencies

HOLDOUT=R/'room/holdout_confirm_001'
AUTH=LOCK/'confirmation.json'


def expected():
    return sorted(f'{d}_{v}_{a}_{t}' for d in ('AlexNet','NetVLAD')
                  for v in ('V00','V10','V01','V11','W') for t in ('SIFT','X')
                  for a in (['A','W'] if v=='W' else ['A']))


def require(ok,name):
    if not ok:
        raise ValueError('Confirmation identity failure: '+str(name))


def released(query,qs,run):
    spec=read(AUTH)
    require(run==spec['run'] and query==HOLDOUT and qs==spec['ids'],'split or query roster')
    receipt=read(query/'release_receipt.json')
    commit=receipt['freeze_commit']
    require(len(commit)==40 and all(c in '0123456789abcdef' for c in commit),'commit')
    blob=subprocess.check_output(['git','show',commit+':'+str(AUTH.relative_to(REPO))],cwd=REPO)
    require(blob==AUTH.read_bytes() and receipt['lock_sha256']==sha(AUTH),'committed lock')
    release=spec['release']
    for name,h in release['sources'].items():
        require(sha(REPO/name)==h,name)
    hloc=dependencies('NetVLAD')[1]/'hloc-src/hloc'
    for name,path in [('hloc',hloc),('kornia',F/'tools/kornia/kornia')]:
        tree={str(f.relative_to(path)):sha(f) for f in sorted(path.rglob('*.py'))}
        require(fingerprint(tree)==spec['dependency_code'][name],name)
    for name in ('AlexNet','X','NetVLAD'):
        require(sha(dependencies(name)[0])==spec['models'][name],name)
    check={k:receipt[k] for k in ('role','scene','freeze_commit','lock_sha256','poses_sha256',
                                   'geometry_sha256','source_sha256','output')}
    require(all(check[k]==v for k,v in release.items() if k!='sources'),'release')
    require(validate_output(query,check)==receipt,'RGB-only receipt')
    return spec


def check_documents(root,docs,spec,qhash,split):
    """Also exercised on development inputs before the holdout lock."""
    require(sorted(docs)==spec['series']==expected(),'must have all 24 unique series')
    require(len(qhash)==40 and sorted(qhash)==spec['ids'],'query bank')
    checked=set()
    for tag,rec in docs.items():
        desc,v,asset,tool=tag.split('_')
        full=asset=='A'
        rank=root/'rank'/desc/v
        choice=root/'choice'/tag
        paths=([root/f'full/{tool}/shard_{i}/solve' for i in range(4)] if full else
               [root/'controls'/tag/'solve'])
        require((rec['scene'],rec['split'],rec['run'],rec['tag'],rec['tool'],rec['asset'],
                 rec['n_pairs'],rec['full'])==('room',split,root.name,tag,tool,asset,
                                               3840 if full else 200,full),tag)
        require(rec['rank']==str(rank) and rec['solved']==list(map(str,paths))
                and rec['choice']==str(choice) and
                set(rec['files'])==set(map(str,[rank,choice,*paths])),tag+' paths')
        ranks=read(rank/'ranks.json')
        camera_ids=spec['gallery_ids']
        require(ranks['descriptor']==desc and ranks['variant']==v and ranks['active']==camera_ids
                and sorted(ranks['ranking'])==spec['ids'] and
                all(sorted(seq)==camera_ids for seq in ranks['ranking'].values()),tag+' rank IDs')
        top={q:gs[:5] for q,gs in ranks['ranking'].items()}
        p=verify(choice)['parents']['params']
        require(p['top']==top and sorted(read(choice/'winners.json'))==spec['ids'],tag+' actual five')
        if rank not in checked:
            p=verify(rank)['parents']['params']
            require(p['model']==spec['models'][desc] and p['q']==qhash and
                    p['g']==spec['rank_rgb'][v] and p['active']==camera_ids,tag+' rank bank')
            checked.add(rank)
        if paths[0] in checked:
            continue
        inputs=spec['local'][asset]
        seen=set()
        for path in paths:
            match=verify(path.parent/'match')
            fit=verify(path)['parents']['params']
            m=match['parents']['params']
            require(fit['match_identity']==match['identity'] and fit['poses']==spec['camera_sha']
                    and fit['match']==match['digest'] and m['tool']==tool
                    and m['model']==spec['models'][tool] and m['local_rgb']==fit['depth']==asset,
                    tag+' local model')
            pairs=read(path/'pairs.json')
            require([(r['q'],r['g']) for r in pairs]==list(map(tuple,m['requested'])),tag+' pair order')
            for r in pairs:
                q,g=r['q'],r['g']
                require((q,g) not in seen and r['local_rgb']==r['depth_id']==asset and
                        r['tool']==tool and r['scene']=='room' and r['split']==split and
                        r['q_sha']==m['q'][q]==qhash[q] and r['g_sha']==m['g'][g]==inputs['rgb'][g]
                        and r['z_sha']==fit['z'][g]==inputs['z'][g],tag+' pair identity')
                seen.add((q,g))
        need={(q,g) for q in qhash for g in (camera_ids if full else top[q])}
        require(seen==need,tag+' coverage')
        checked.update(paths)


def complete(root,docs):
    spec=released(HOLDOUT,sorted(p.stem for p in (HOLDOUT/'rgb').glob('*.png')),root.name)
    require(root==R/'room'/spec['run'],'only the preassigned run is allowed')
    qhash={r['id']:r['sha256']['rgb'] for r in read(HOLDOUT/'manifest.json')['frames']}
    check_documents(root,docs,spec,qhash,'confirm')
    seal=root/'all_blind.json'
    content=dict(lock=sha(AUTH),release=sha(HOLDOUT/'release_receipt.json'),
                 series={k:sha(root/'series'/(k+'.json')) for k in sorted(docs)})
    if seal.exists():
        require(read(seal)['binding']==content,'immutable blind seal')
    else:
        write(seal,dict(binding=content,sealed=now()))
    # No query pose file may be opened by this gate before the above checks.
    require(sha(R/'room/geometry_holdout_001/poses.json')==spec['release']['poses_sha256'],'truth')
    require(sha(L/'gallery_low.json')==spec['camera_sha'],'gallery poses')
