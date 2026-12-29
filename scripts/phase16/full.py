"""Blind arbitrary-product lab. Each shard is a Cartesian product, never pooled five-tuples."""
import argparse
from scripts.phase12.runtime import read,sha,fingerprint,write,now
from .freeze import R,F,L,LOCK
from .pairs import infer,load_candidates
from .ledger import files_for


def direct(case,tool):
    prev=R/'room/cross_001'/(case+'_'+tool)
    idx=read(prev/'match/index.json')
    fits=read(prev/'solve/pnp/result')['native']
    rows={}
    for i,(q,slots,fit) in enumerate(zip(idx['q'],idx['slots'],fits,strict=True)):
        for j,(slot,r) in enumerate(zip(slots,fit['attempts'],strict=True)):
            rows[q,idx['g'][slot]]=dict(points_sha=idx['hashes'][i*5+j],
                       raw=idx['native'][i*5+j],**{k:v for k,v in r.items() if k!='rank'})
    assert len(rows)==200
    return rows


def compare(reference,bank):
    hits=0
    for key,row in reference.items():
        if key in bank:
            other=bank[key]
            for k,v in row.items():
                if other.get(k)!=v:
                    raise ValueError((key,k,v,other.get(k)))
            hits+=1
    return hits


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=('dev','confirm'),default='dev')
    ap.add_argument('--run',required=True)
    ap.add_argument('--tool',choices=('X','SIFT'),required=True)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root=R/'room'/args.run/'full'/args.tool
    dev=args.split=='dev'
    local=F/'room/build_001/observe/M90/gallery'
    query=L.parent/'capture_001/confirm' if dev else R/'room/holdout_confirm_001'
    cam=L/'gallery_low.json'
    plan=read(LOCK/'development.json')['room']
    qs=plan['query'] if dev else sorted(p.stem for p in (query/'rgb').glob('*_h018.png'))
    gs=plan['gallery']
    if not dev:
        from .authorize import released
        released(query,qs,args.run)
    assert len(set(qs))==len(qs)==40 and len(set(gs))==len(gs)==96
    inv=read(LOCK/'inputs.json')
    for key,base,ids,mode in [('room_A',local,gs,'rgb'),('room_A',local,gs,'z')]+(
                             [('room_q',query,qs,'rgb')] if dev else []):
        ext='.npy' if mode=='z' else '.png'
        assert all(inv[key]['sha256'][mode+'/'+k+ext]==v for k,v in files_for(base,ids,mode).items())
    assert sha(cam)==inv['room_cameras']['sha256']['gallery_low.json']
    for n in range(4):
        subset=qs[10*n:10*n+10]
        path=infer(root/f'shard_{n}','room',args.split,query,local,'A',cam,args.tool,
                   [(q,g) for q in subset for g in gs],check=args.verify)
        bank=load_candidates([path],subset,gs,full=True)
        checks={case:compare(direct(case,args.tool),bank) for case in ('AAA','WAA')} if dev else {}
        assert all(n==50 for n in checks.values())
        print('pairs',len(bank),'direct matches',checks,flush=True)
    paths=[root/f'shard_{n}/solve' for n in range(4)]
    bank=load_candidates(paths,qs,gs,full=True)
    output=dict(n=len(bank),split=args.split,tool=args.tool,pairs=fingerprint(sorted(bank)),
                shards=[sha(p/'pairs.json') for p in paths])
    seal=root/'seal.json'
    if args.verify or seal.exists():
        assert read(seal)==output
    else:
        write(seal,output)
    print(now(),'SEALED',output,flush=True)


if __name__=='__main__':
    main()
