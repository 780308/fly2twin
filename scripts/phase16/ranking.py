"""Independent anonymous retrieval with explicit ID recovery and measured latencies."""
from time import perf_counter
import numpy as np
from scripts.phase12.runtime import sha,write,read,now
from scripts.phase15.replay import ordered
from .ledger import code,stage,files_for
from .transport import stream,dependencies,WEIGHTS


def retrieve(out,query,gallery,descriptor,variant,*,eligibility=None,check=False):
    qs=sorted(p.stem for p in (query/'rgb').glob('*_h018.png'))
    gs=sorted(p.stem for p in (gallery/'rgb').glob('*.png'))
    if not qs or not gs or descriptor not in ('AlexNet','NetVLAD'):
        raise ValueError('Invalid retrieval request')
    if eligibility is not None:
        active=[k for k in gs if k in eligibility]
        if sorted(eligibility)!=active:
            raise ValueError('Missing eligible IDs')
    else:
        active=[k for k,v in zip(gs,ordered(gallery,gs),strict=True) if v.any()]
    if len(active)<5:
        raise ValueError('Insufficient non-empty gallery')
    _,ext=dependencies(descriptor)
    extra=['phase16/alex.py','phase13/blind.py'] if descriptor=='AlexNet' else ['phase16/vpr.py']
    modules=code(['phase16/ranking.py','phase16/transport.py','phase15/replay.py',*extra])
    if descriptor=='NetVLAD':
        source=ext/'hloc-src/hloc'
        modules.update({str(p.relative_to(ext)):sha(p) for p in sorted(source.rglob('*.py'))})
    params=dict(q=files_for(query,qs,'rgb'),g=files_for(gallery,gs,'rgb'),active=active,
                descriptor=descriptor,variant=variant,seed=918286,ranking='stable descending cosine',
                code=modules,model=WEIGHTS[descriptor])
    def run(path):
        rng=np.random.default_rng(params['seed'])
        qi=rng.permutation(len(qs))
        gi=rng.permutation([gs.index(k) for k in active])
        q=ordered(query,qs)[qi]
        g=ordered(gallery,gs)[gi]
        if not q.any(axis=(1,2,3)).all():
            raise ValueError('Unexpected empty query. Investigate before continuing.')
        fpath=stream(path/'features',descriptor,[q,g])
        with fpath.open('rb') as f:
            matrix,qf,gf,cost,qt=[np.load(f,allow_pickle=False) for _ in range(5)]
            ctrl=np.load(f,allow_pickle=False).tolist() if descriptor=='AlexNet' else None
            assert not f.read(1)
        if matrix.shape!=(len(qi),len(gi)) or not np.isfinite(matrix).all():
            raise ValueError('Non-finite or incomplete scores')
        for features,n in [(qf,len(qi)),(gf,len(gi))]:
            assert features.shape==(n,9216 if descriptor=='AlexNet' else 4096)
            np.testing.assert_allclose(np.linalg.norm(features,axis=1),1,atol=2e-6)
        if ctrl and ctrl!=[len(gi),len(gi)]:
            raise ValueError(('Self-retrieval failed',ctrl))
        latencies={}
        ranks={}
        scores={}
        for i,row,enc in zip(qi,matrix,qt,strict=True):
            tick=perf_counter()
            order=np.argsort(-row,kind='stable')
            latency=perf_counter()-tick
            ranks[qs[i]]=[gs[gi[j]] for j in order]
            scores[qs[i]]=row[order].tolist()
            latencies[qs[i]]=dict(extract_s=float(enc),matrix_s=cost[3]/len(qi),sort_s=latency)
        write(path/'ranks.json',dict(ranking=ranks,scores=scores,descriptor=descriptor,variant=variant,
              active=active,empty=[k for k in gs if k not in active],opaque_q=qi.tolist(),opaque_g=gi.tolist(),
              self_test=ctrl,output_sha=sha(fpath),sealed=now(),query_s=latencies,
              timing=dict(load_s=cost[0],gallery_s=cost[1],queries_s=cost[2],matrix_s=cost[3],gpu_mib=cost[4])))
    return stage(out,params,run,check)


def assert_xv(path,old):
    """Post-rank check. Use the stored float32 sorted scores, not an approximate top-5."""
    r=read(path/'ranks.json')
    p=read(old/'ranks.json')
    assert all(r[k]==p[k] for k in ('ranking','opaque_q','opaque_g','self_test','empty'))
    with (old/'rank/result').open('rb') as f:
        _,scores,_=[np.load(f,allow_pickle=False) for _ in range(3)]
        assert not f.read(1)
    qs=sorted(r['ranking'])
    np.testing.assert_array_equal(scores,[r['scores'][qs[i]] for i in r['opaque_q']])
