"""Dispatch only opaque top-five fits from each sealed gallery order, or solve W controls."""
import argparse
from scripts.phase12.runtime import read,sha
from .freeze import R,F,L
from .ledger import verify
from .pairs import infer
from .decision import top
from .series import register
from .room_rank import VARIANTS


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True)
    ap.add_argument('--split',choices=('dev','confirm'),default='dev')
    ap.add_argument('--tools',nargs='+',choices=('SIFT','X'),default=['X','SIFT'])
    ap.add_argument('--descriptors',nargs='+',choices=('AlexNet','NetVLAD'),default=['AlexNet','NetVLAD'])
    ap.add_argument('--world',action='store_true',help='Also compute original W RGB/z controls')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    root=R/'room'/args.run
    split=args.split
    cap=L.parent/'capture_001'
    qroot=cap/'confirm' if split=='dev' else R/'room/holdout_confirm_001'
    if split=='confirm':
        from .authorize import released
        released(qroot,sorted(p.stem for p in (qroot/'rgb').glob('*.png')),args.run)
    for tool in args.tools:
        full=root/'full'/tool
        sol=[full/f'shard_{i}/solve' for i in range(4)]
        seal=read(full/'seal.json')
        assert seal['shards']==[sha(p/'pairs.json') for p in sol] and seal['n']==3840
        for desc in args.descriptors:
            for v in VARIANTS:
                rank=root/'rank'/desc/v
                verify(rank)
                tag='_'.join([desc,v,'A',tool])
                register(root,tag,'room',split,'A',tool,rank,sol,root/'choice'/tag,True,check=args.verify)
                if not args.world or not (v=='W' or (desc=='AlexNet' and v=='V00' and split=='dev')):
                    continue
                wtag='_'.join([desc,v,'W',tool])
                ranked=top(read(rank/'ranks.json')['ranking'])
                pairs=[(q,g) for q in sorted(ranked) for g in ranked[q]]
                solved=infer(root/'controls'/wtag,'room',split,qroot,cap/'gallery_low','W',
                             L/'gallery_low.json',tool,pairs,check=args.verify)
                register(root,wtag,'room',split,'W',tool,rank,[solved],root/'choice'/wtag,False,check=args.verify)


if __name__=='__main__':
    main()
