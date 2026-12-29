"""I/O side of blind localization. File names and permutation keys stay here."""
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scripts.phase12.runtime import read,write,sha,now
from .anonymous import stream
from .geometry import cells
from .intake import K


def image(folder,key):
    with Image.open(folder/'rgb'/(key+'.png')) as im:
        if im.size!=(640,480) or im.mode!='RGB':
            raise ValueError(key)
        return np.array(im)


def ordered(folder,ids):
    return np.stack([image(folder,k) for k in ids])


def rankings(out,query,library):
    q=sorted(p.stem for p in (query/'rgb').glob('*_h018.png'))
    g=sorted(p.stem for p in (library/'rgb').glob('*.png'))
    if len(q)!=40 or len(g)!=96:
        raise ValueError(f'Unexpected roster {len(q)} {len(g)}')
    rng=np.random.default_rng(918286)
    qa,ga=ordered(query,q),ordered(library,g)
    mask=np.any(ga,axis=(1,2,3))
    avail=np.flatnonzero(mask)
    qi,gi=rng.permutation(len(q)),rng.permutation(avail)
    if not np.all(qa.any(axis=(1,2,3))) or len(gi)<5:
        raise ValueError('Empty query or insufficient full gallery, retain and investigate')
    with stream(out/'rank','rank',[qa[qi],ga[gi]]).open('rb') as f:
        rr,ss,ctrl=[np.load(f,allow_pickle=False) for _ in range(3)]
        assert not f.read(1)
    assert np.all(np.sort(rr,axis=1)==np.arange(len(gi))) and np.all(np.diff(ss,axis=1)<=0)
    ranking={q[i]:[g[gi[j]] for j in ranks] for i,ranks in zip(qi,rr,strict=True)}
    write(out/'ranks.json',dict(ranking=ranking,empty=[g[i] for i in np.flatnonzero(~mask)],
                                self_test=ctrl.tolist(),opaque_q=qi.tolist(),opaque_g=gi.tolist(),
                                stamp=now(),sha=sha(out/'rank/result')))
    return ranking


def filter_native(raw,kind):
    if kind=='SIFT':
        return raw
    keep=[]
    qseen,gseen=set(),set()
    xy=np.floor(raw[:,:4]+.5).astype(int)
    for i in np.argsort(-raw[:,4],kind='stable'):
        x,y,u,v=xy[i]
        if (x,y) in qseen or (u,v) in gseen or not (0<=x<640 and 0<=y<480 and 0<=u<640 and 0<=v<480):
            continue
        keep.append(i)
        qseen.add((x,y))
        gseen.add((u,v))
        if len(keep)==2048:
            break
    return raw[keep].astype(float)


def grid_limit(points):
    which=cells(points[:,:2])
    keep=np.zeros(len(which),bool)
    for cell in np.unique(which):
        ids=np.flatnonzero(which==cell)
        keep[ids[np.argsort(-points[ids,4],kind='stable')[:8]]]=True
    return keep


def matches(out,kind,query,library,candidates):
    rng=np.random.default_rng(918286)
    q=rng.permutation(sorted(candidates)).tolist()
    g=rng.permutation(sorted({x for v in candidates.values() for x in v})).tolist()
    slots=np.array([[g.index(k) for k in candidates[i]] for i in q])
    assert slots.shape==(len(q),5)
    pairs=np.column_stack([np.repeat(np.arange(len(q)),5),slots.ravel()])
    order=rng.permutation(len(pairs))
    with stream(out/'pixels',kind,[ordered(query,q),ordered(library,g),pairs[order]]).open('rb') as f:
        raw,counts,times,usage=[np.load(f,allow_pickle=False) for _ in range(4)]
        assert not f.read(1)
    assert len(raw)==sum(counts) and len(times)==len(pairs)==len(counts)
    raw_pairs=np.split(raw,counts.cumsum()[:-1])
    inverse=np.argsort(order)
    pp=[filter_native(raw_pairs[i],kind) for i in inverse]
    data=np.concatenate(pp)
    kept=np.array(list(map(len,pp))).reshape(slots.shape)
    grid=np.concatenate([grid_limit(p) for p in pp])
    np.savez(out/'matches.npz',points=data,counts=kept,slots=slots,grid=grid)
    shas=[sha256(p.astype('<f8').tobytes()).hexdigest() for p in pp]
    write(out/'index.json',dict(q=q,g=g,kind=kind,order=order.tolist(),slots=slots.tolist(),hashes=shas,
                                native=counts[inverse].tolist(),seconds=times[inverse].tolist(),load_s=usage[0],
                                peak_mib=usage[1]/2**20,reserved_mib=usage[2]/2**20,
                                raw_sha=sha(out/'pixels/result'),matches_sha=sha(out/'matches.npz'),sealed=now()))


def solve(out,match,gal_poses,depth,world=None):
    idx=read(match/'index.json')
    assert sha(match/'matches.npz')==idx['matches_sha']
    with np.load(match/'matches.npz') as f:
        points,counts,slots,grid=(f[k] for k in ('points','counts','slots','grid'))
    poses={r['id']:r for r in read(gal_poses)['frames']}
    assert all(r['K']==K for r in poses.values())
    gp=np.asarray([poses[k]['c2w'] for k in idx['g']],float)
    def z(folder):
        if folder is None:
            return np.empty(0)
        return np.stack([np.load(folder/'z'/(k+'.npy'),allow_pickle=False) for k in idx['g']])
    pred=stream(out/'pnp','solve',[points,counts,slots,np.asarray(K,float),gp,z(depth),z(world),grid])
    raw=read(pred)
    if world:
        for a,b in zip(raw['common_A'],raw['common_W'],strict=True):
            assert [r['index_sha'] for r in a['attempts']]==[r['index_sha'] for r in b['attempts']]
    write(out/'seal.json',dict(utc=now(),matches=sha(match/'index.json'),output=sha(pred),
                               gallery=sha(gal_poses),modes=list(raw)))
