"""Independent matcher and solver for any unique subset of the query × gallery product."""
from hashlib import sha256
from time import perf_counter

import numpy as np
from scripts.phase12.runtime import read,write,sha,fingerprint,now
from scripts.phase14.localize.pnp import CONFIG
from scripts.phase15.replay import ordered,filter_native
from .freeze import K,F
from .ledger import stage,code,files_for,verify
from .transport import stream,dependencies,WEIGHTS

MODULES=('phase16/pairs.py','phase16/transport.py','phase15/replay.py','phase15/intake.py',
         'phase14/localize/pnp.py')
PARAMS=dict(sift=CONFIG,X=dict(name='indoor',fp32=True,tf32=False,seed=13,
            stable_descending=True,dedup_nearest_both=True,limit=2048))
NO_WEIGHTS=fingerprint('OpenCV SIFT 2048 mutual L2')


def match(out,scene,split,query,local,rgb_id,tool,pairs,*,seed=918286,check=False):
    """Only original RGB arrays and opaque pairs cross the matcher boundary."""
    if not pairs or len(pairs)!=len(set(pairs)) or tool not in ('SIFT','X'):
        raise ValueError('Missing, repeated, or invalid match request')
    qnames,gnames=map(sorted,map(set,zip(*pairs)))
    qhash=files_for(query,qnames,'rgb')
    ghash=files_for(local,gnames,'rgb')
    modules=code([*MODULES,'phase15/pixels.py'])
    if tool=='X':
        kornia=F/'tools/kornia'
        modules.update({'kornia/'+str(p.relative_to(kornia)):sha(p)
                        for p in sorted((kornia/'kornia').rglob('*.py'))})
    dependencies(tool)
    request=dict(scene=scene,split=split,local_rgb=rgb_id,tool=tool,q=qhash,g=ghash,
                 requested=pairs,code=modules,model=WEIGHTS.get(tool,NO_WEIGHTS),seed=seed,params=PARAMS)
    def execute(folder):
        rng=np.random.default_rng(seed)
        q=rng.permutation(qnames).tolist()
        g=rng.permutation(gnames).tolist()
        slots=np.array([(q.index(i),g.index(j)) for i,j in pairs])
        order=rng.permutation(len(pairs))
        path=stream(folder/'pixels',tool,[ordered(query,q),ordered(local,g),slots[order]])
        with path.open('rb') as f:
            raw,counts,times,usage=[np.load(f,allow_pickle=False) for _ in range(4)]
            assert not f.read(1)
        if len(raw)!=counts.sum() or len(counts)!=len(pairs) or len(times)!=len(pairs):
            raise ValueError('Incorrect matcher cardinality')
        pieces=np.split(raw,counts.cumsum()[:-1])
        records=[]
        selected=[]
        for (qid,gid),i in zip(pairs,np.argsort(order),strict=True):
            t0=perf_counter()
            points=filter_native(pieces[i],tool)
            elapsed=perf_counter()-t0
            selected.append(points)
            records.append(dict(q=qid,g=gid,q_sha=qhash[qid],g_sha=ghash[gid],
                           raw=int(counts[i]),native_sha=sha256(pieces[i].tobytes()).hexdigest(),
                           points_sha=sha256(points.astype('<f8').tobytes()).hexdigest(),
                           match_s=float(times[i]),filter_s=elapsed))
        np.savez(folder/'matches.npz',points=np.concatenate(selected),counts=np.array(list(map(len,selected))),
                 slots=slots[:,1])
        write(folder/'index.json',dict(q=q,g=g,pairs=records,opaque=slots[order].tolist(),
              order=order.tolist(),output=sha(folder/'matches.npz'),raw=sha(path),sealed=now(),
              load_s=float(usage[0]),peak_mib=usage[1]/2**20,reserved_mib=usage[2]/2**20))
    return stage(out,request,execute,check)


def solve(out,match_dir,depth,depth_id,cameras,*,check=False):
    rec=verify(match_dir)
    m=rec['parents']['params']
    idx=read(match_dir/'index.json')
    plan=read(cameras)
    gp={r['id']:r for r in plan['frames']}
    if (len(gp)!=len(plan['frames']) or plan['K']!=K or plan['convention']!='opencv_c2w'
            or any(r['K']!=K or r['height_m']!=.18 for r in gp.values())):
        raise ValueError('Invalid gallery calibration / roster')
    roles=('scene','split','local_rgb','tool','model')
    identities={key:m[key] for key in roles}
    zhash=files_for(depth,idx['g'],'z')
    modules=code([*MODULES,'phase16/lift.py','phase15/solve.py'])
    params=dict(**identities,depth=depth_id,match=rec['digest'],match_identity=rec['identity'],
                z=zhash,poses=sha(cameras),config=CONFIG,code=modules)
    version=dict(**identities,depth_id=depth_id,K_sha=fingerprint(K),
                 code_sha=fingerprint({**m['code'],**modules}),params_sha=fingerprint(PARAMS))
    def execute(folder):
        if sha(match_dir/'matches.npz')!=idx['output']:
            raise ValueError('Match bytes changed')
        with np.load(match_dir/'matches.npz',allow_pickle=False) as data:
            points,counts,slots=[data[k] for k in ('points','counts','slots')]
        poses=np.asarray([gp[k]['c2w'] for k in idx['g']],float)
        z=np.stack([np.load(depth/'z'/(k+'.npy'),allow_pickle=False) for k in idx['g']])
        if z.shape[1:]!=(480,640) or not np.issubdtype(z.dtype,np.floating):
            raise ValueError('Expected optical-axis depths in metres')
        path=stream(folder/'pnp','PnP',[points,counts,slots,np.asarray(K,float),poses,z])
        rows=read(path)
        candidates=[]
        for item,j,count,fit in zip(idx['pairs'],slots,counts,rows,strict=True):
            key=idx['g'][j]
            if key!=item['g'] or fit['matches']!=count:
                raise ValueError('Opaque inversion mismatch')
            candidates.append(dict(**version,**item,z_sha=zhash[key],pose_sha=fingerprint(gp[key]['c2w']),**fit))
        write(folder/'pairs.json',candidates)
        write(folder/'sealed.json',dict(time=now(),pnp=sha(path),matches=idx['output'],
              n=len(candidates),candidates=sha(folder/'pairs.json')))
    return stage(out,params,execute,check)


def infer(out,scene,split,query,local,asset,cameras,tool,pairs,*,seed=918286,check=False):
    md=match(out/'match',scene,split,query,local,asset,tool,pairs,seed=seed,check=check)
    return solve(out/'solve',md,local,asset,cameras,check=check)


def load_candidates(paths,query_ids,gallery_ids,full=False):
    """Join on IDs. Exact coverage cannot be inferred by filling missing entries."""
    bank={}
    versions=set()
    for path in paths:
        verify(path)
        seal=read(path/'sealed.json')
        if seal['candidates']!=sha(path/'pairs.json'):
            raise ValueError('Tampered candidates')
        for r in read(path/'pairs.json'):
            key=(r['q'],r['g'])
            if key in bank or key[0] not in query_ids or key[1] not in gallery_ids:
                raise ValueError(('Duplicate or unexpected pair',key))
            versions.add(tuple(r[k] for k in ('scene','split','local_rgb','depth_id','tool',
                                               'K_sha','code_sha','params_sha','model')))
            bank[key]=r
    if len(versions)!=1 or (full and len(bank)!=len(query_ids)*len(gallery_ids)):
        raise ValueError('Incompatible or incomplete candidate shards')
    return bank
