"""Separate ICL station-selection experiment. No retrieval intervention here."""
import argparse
from scripts.phase12.runtime import read,sha
from .freeze import H,F,R,LOCK
from .ranking import retrieve,assert_xv
from .pairs import infer
from .series import register
from .decision import top

OLD=('G36','M36','R36_13','R36_37','R36_73')
NEW=('T36','T36_directed','T36_random_13','T36_random_37','T36_random_73','T36_direction')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='localize_001')
    ap.add_argument('--build',default='build_001')
    ap.add_argument('--groups',nargs='+',default=[*NEW,*OLD])
    ap.add_argument('--rank-only',action='store_true')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root=R/'icl'/args.run
    query=H/'capture/dev/data'
    cameras=H/'lists/gallery_low.json'
    fixed=F/'icl/acquisition_001/dev/fixed.json'
    inputs=read(LOCK/'inputs.json')
    assert sha(fixed)==inputs['files'][str(fixed)]
    for group in args.groups:
        base=root/group
        local=((F/'icl/build_001' if group in OLD else R/'icl'/args.build)/'observe'/group/'gallery')
        manifest=read(local/'manifest.json')
        assert manifest['requests_sha256']==sha(cameras) and manifest['asset']=='A_'+group
        assert manifest['total']==96 and not manifest['errors']
        rank=retrieve(base/'rank',query,local,'AlexNet','V00',check=args.verify)
        if group in (*OLD,'T36'):
            assert_xv(rank,F/'icl/acquisition_001/dev/rank'/group)
        if args.rank_only:
            continue
        own=top(read(rank/'ranks.json')['ranking'])
        common=read(fixed)
        assert sorted(own)==sorted(common)==read(LOCK/'development.json')['icl']['dev']
        pairs=[(q,g) for q in sorted(own) for g in dict.fromkeys(own[q]+common[q])]
        path=infer(base/'X','icl','dev',query,local,group,cameras,'X',pairs,check=args.verify)
        for name,order in [('own',rank),('fixed',fixed)]:
            register(root,group+'_'+name,'icl','dev',group,'X',order,[path],base/name,
                     False,check=args.verify)


if __name__=='__main__':
    main()
