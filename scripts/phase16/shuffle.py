"""Post-hoc implementation tests. Never feed these probe rankings to an experiment."""
import argparse
from scripts.phase12.runtime import read,write,sha
from .freeze import R,L,F,D,LOCK
from .pairs import infer,load_candidates
from .decision import decide
from .choose import choose

FIXTURES={'X':[('V00','confirm0_00_h018'),('V11','confirm3_06_h018'),('V11','confirm0_00_h018')],
          'SIFT':[('V00','confirm2_02_h018'),('V10','confirm2_01_h018'),('V11','confirm0_00_h018')]}
IGNORE={'pnp_s','match_s','filter_s'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tool',choices=FIXTURES,required=True)
    ap.add_argument('--run',default='shuffle_001')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root=R/'room/dev_001'
    tool=args.tool
    base=R/'room'/args.run/tool
    dev=read(LOCK/'development.json')['room']
    bank=load_candidates([root/f'full/{tool}/shard_{i}/solve' for i in range(4)],
                         dev['query'],dev['gallery'],True)
    cases=[]
    for v,q in FIXTURES[tool]:
        tag=f'AlexNet_{v}_A_{tool}'
        order=read(root/f'rank/AlexNet/{v}/ranks.json')['ranking'][q][:5]
        detail=next(r for r in read(root/f'scored/{tag}/queries.json') if r['q']==q)
        cases.append((detail['state'],q,order,detail['g']))
    if tool=='SIFT':
        q='confirm0_01_h018'
        tie=['g007_h018','g017_h018']
        bad=[g for g in dev['gallery'] if bank[q,g]['status']!='SOLVED'][:3]
        assert bank[q,tie[0]]['inliers']==bank[q,tie[1]]['inliers']==63
        cases.append(('TIED_INLIERS',q,tie+bad,tie[1]))
    requested=list(dict.fromkeys((q,g) for _,q,row,_ in cases for g in row))
    # A different shard size, opposite input order and a fresh process.
    loc=F/'room/build_001/observe/M90/gallery'
    path=infer(base/'restart','room','dev',L.parent/'capture_001/confirm',loc,'A',L/'gallery_low.json',
               tool,requested[::-1],seed=918287,check=args.verify)
    fresh=load_candidates([path],dev['query'],dev['gallery'])
    for k in requested:
        assert {n:v for n,v in fresh[k].items() if n not in IGNORE}=={
                n:v for n,v in bank[k].items() if n not in IGNORE},k
    records=[]
    for i,(name,q,order,g) in enumerate(cases):
        out=decide(base/f'case_{i}',{q:order[::-1]},fresh,check=args.verify)
        w=read(out/'winners.json')[q]
        assert w['g']==g
        records.append(dict(probe=name,q=q,original=order,reverse_chosen=w['chosen'],winner=g))
    # No exact double ties occur in either full bank. This edge test is synthetic.
    assert choose([(False,None,None),(True,18,1.),(False,None,None),(True,18,1.),(True,13,.4)])==2
    report=dict(run=args.run,restarted_unique=len(requested),match_pose_identical=True,cases=records,
                synthetic_double_tie_current_rank=2,seal=sha(path/'sealed.json'))
    out=D/'evidence/review'/('shuffle_'+tool+'.json')
    if args.verify:
        assert read(out)==report
    else:
        write(out,report)
    print(report)


if __name__=='__main__':
    main()
