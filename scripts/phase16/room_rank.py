"""All planned retrieval conditions. No scoring or access to candidate solutions."""
import argparse
from scripts.phase12.runtime import read,sha
from .freeze import L,R,F,LOCK
from .ranking import retrieve,assert_xv

VARIANTS=('V00','V11','V10','V01','W')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=('dev','confirm'),default='dev')
    ap.add_argument('--run',required=True)
    ap.add_argument('--descriptor',choices=('AlexNet','NetVLAD'),required=True)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    dev=args.split=='dev'
    query=L.parent/'capture_001/confirm' if dev else R/'room/holdout_confirm_001'
    gallery=R/'room/gallery_001'
    world=L.parent/'capture_001/gallery_low'
    if not dev:
        from .authorize import released
        released(query,sorted(p.stem for p in (query/'rgb').glob('*.png')),args.run)
    ref=read(gallery/'receipt.json')
    assert ref['status']=='PASS' and ref['total']==96
    assert ref['local_manifest_sha256']==sha(F/'room/build_001/observe/M90/gallery/manifest.json')
    for variant in VARIANTS:
        path=R/'room'/args.run/'rank'/args.descriptor/variant
        eligible=ref['candidate_gallery_ids'] if variant!='W' else None
        retrieve(path,query,world if variant=='W' else gallery/variant,args.descriptor,variant,
                 eligibility=eligible,check=args.verify)
        ranks=read(path/'ranks.json')
        assert len(ranks['ranking'])==40 and ranks['active']==read(LOCK/'development.json')['room']['gallery']
        if dev and args.descriptor=='AlexNet' and variant in ('V00','W'):
            previous=F/'room/formal_001/confirm/rank'/('M90' if variant=='V00' else 'W')
            assert_xv(path,previous)
            print('XV score / rank exact',variant,flush=True)


if __name__=='__main__':
    main()
