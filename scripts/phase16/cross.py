"""Controlled direct XV-compatible reruns. This process never opens query poses."""
import argparse
from scripts.phase12.runtime import read, write, files, sha, revision, now
from scripts.phase15 import replay
from .freeze import L, F, R, LOCK

CASES = {'WAA': None, 'WWW': ('W','native'), 'AWW': ('Wfix','world'), 'AAA': ('M90','native')}


def audit(path, stem, kind, case):
    idx=read(path/'match/index.json')
    raw=read(path/'solve/pnp/result')['native']
    tag,mode=CASES[case]
    name=tag+'_'+kind
    historical=read(stem/'match'/name/'index.json')
    old=read(stem/('solve' if tag=='W' else 'intervene')/name/'pnp/result')[mode]
    for k in ('q','g','order','slots','hashes','native'):
        assert idx[k]==historical[k],(case,kind,k)
    assert len(idx['hashes'])==200 and len(raw)==len(old)==40
    for q,r,h in zip(idx['q'],raw,old,strict=True):
        if (r['attempts'],r['chosen'])!=(h['attempts'],h['chosen']):
            raise ValueError((case,kind,q,r,h))
    return dict(identical=200,chosen=40,historical=name,mode=mode)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='cross_001')
    args=ap.parse_args()
    root=R/'room'/args.run
    root.mkdir(parents=True)
    cap=L.parent/'capture_001'
    query=cap/'confirm'
    old=F/'room/formal_001/confirm'
    libraries={'A':F/'room/build_001/observe/M90/gallery','W':cap/'gallery_low'}
    write(root/'input.json',dict(git=revision(),lock=sha(LOCK/'development.json'),
         created=now(),libraries={t:str(p) for t,p in libraries.items()},query=str(query),
         cameras=sha(L/'gallery_low.json'),sources={k:sha(p/'manifest.json') for k,p in libraries.items()}))
    audit_log={}
    ranks={}
    for key in ('W','A'):
        path=root/'rank'/key
        ranks[key]=replay.rankings(path,query,libraries[key])
        previous=old/'rank'/('M90' if key=='A' else 'W')
        assert ranks[key]==read(previous/'ranks.json')['ranking']
        assert sha(path/'rank/result')==sha(previous/'rank/result')
        print(key,'all 3840 rankings and scores identical',flush=True)
    for case,hist in CASES.items():
        rank,rgb,z=case
        pairs={k:v[:5] for k,v in ranks[rank].items()}
        for kind in ('X','SIFT'):
            path=root/(case+'_'+kind)
            replay.matches(path/'match',kind,query,libraries[rgb],pairs)
            replay.solve(path/'solve',path/'match',L/'gallery_low.json',libraries[z])
            assert read(path/'solve/seal.json')['output']==sha(path/'solve/pnp/result')
            rec=audit(path,old,kind,case) if hist else dict(new=200)
            audit_log[path.name]=dict(**rec,rank=rank,local_rgb=rgb,depth=z,hashes=files(path))
            write(root/'checks.json',audit_log)
            print(path.name,rec,flush=True)
    write(root/'seal.json',dict(time=now(),checks=sha(root/'checks.json'),
          rank={k:files(root/'rank'/k) for k in ranks},input_sha=sha(root/'input.json')))


if __name__=='__main__':
    main()
