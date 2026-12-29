"""Development inventory. Read only the XV/XIV inputs, never the XVI outcomes."""
from pathlib import Path
import argparse
from scripts.phase12.runtime import REPO, read, write, sha, files, fingerprint
from scripts.phase14.localize.pnp import CONFIG
from scripts.phase15.anonymous import WEIGHTS

BASE = REPO.parent / 'fly2twin_work'
H = BASE / 'phase14_robot_view/icl/main_001'
F = BASE / 'phase15_task_real2sim'
R = BASE / 'phase16_localization_retrieval'
L = F / 'room/prep_001/lists'
D = REPO / 'study/phase16'
LOCK = D / 'evidence/locks'
K = [[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]]
OLD = 'd42357cf70e4dfc0a5c2a70a0efee01affd8a80e'


def freeze():
    cap = F / 'room/prep_001/capture_001'
    a = F / 'room/build_001/observe/M90/gallery'
    w = cap / 'gallery_low'
    roots = dict(room_q=cap/'confirm', room_W=w, room_A=a, room_cameras=L,
                 room_scene=F/'room/build_001/package/M90/scene', room_model=L.parent/'source',
                 icl_build=H/'capture/build/data', icl_q=H/'capture/dev/data',
                 icl_regression=H/'capture/confirm/data', icl_W=H/'capture/gallery_low/data',
                 icl_A=H/'observe/dev/A_M90/gallery')
    for t in ('M36','G36','T36','R36_13','R36_37','R36_73'):
        roots['icl_'+t] = F/'icl/build_001/observe'/t/'gallery'
    inv = {k: dict(root=str(p), sha256=files(p)) for k,p in roots.items()}
    inputs = [BASE/'models/torch/hub/checkpoints/alexnet-owt-7be5be79.pth',
              F/'tools/loftr/loftr_indoor.ckpt', F/'icl/acquisition_001/dev/fixed.json',
              *sorted((F/'room/release_001').glob('*.json'))]
    assert [sha(f) for f in inputs[:2]] == [WEIGHTS['rank'], WEIGHTS['X']]
    inv['files'] = {str(p):sha(p) for p in inputs}
    tracked = [REPO/p for p in ('scripts/phase13/blind.py','scripts/phase14/localize/pnp.py',
               'scripts/phase15/pixels.py','scripts/phase15/replay.py','scripts/phase15/solve.py',
               'scripts/phase15/select_worker.py','scripts/phase13/mesh.py',
               'study/phase15/evidence/locks/frozen_pairs.json',
               'study/phase15/evidence/tables/selector_input.json')]
    tracked += sorted((REPO/'study/phase14/lists').glob('*.json'))
    tracked += sorted((REPO/'study/phase15/evidence/selection/icl').glob('*.*'))
    inv['tracked'] = {str(p.relative_to(REPO)):sha(p) for p in tracked}
    def frames(path, n):
        x = read(path)
        rows = {r['id']:r for r in x['frames']}
        assert len(rows) == n == len(x['frames'])
        assert all(r['K'] == K and [r['width'],r['height']] == [640,480] for r in rows.values())
        return rows
    cg = frames(L/'gallery_low.json',96)
    wg = frames(w/'manifest.json',96)
    am = read(a/'manifest.json')
    assert sha(L/'gallery_low.json') == am['requests_sha256']
    assert am['model'].items() <= inv['room_scene']['sha256'].items()
    assert all(wg[k]['c2w']==cg[k]['c2w'] for k in cg)
    assert len(am['frames']) == 96 and set(cg) == {r['id'] for r in am['frames']}
    for r in am['frames']:
        for sub,ext in [('rgb','.png'),('z','.npy')]:
            assert inv['room_A']['sha256'][sub+'/'+r['id']+ext] == r[sub+'_sha256']
    assert read(L/'lock.json')['glb_sha256'] in inv['room_model']['sha256'].values()
    cq = frames(L/'confirm_low.json',40)
    poses = frames(cap/'confirm/manifest.json',80)
    assert all(poses[k]['c2w']==cq[k]['c2w'] for k in cq)
    icl = REPO/'study/phase14/lists'
    dev = dict(base=OLD, protocol=sha(D/'protocol.md'), inputs=fingerprint(inv),
               camera=dict(K=K, convention='OpenCV c2w z metres',pixels=[640,480],
                           clip=[0.05,10],build_z=[0.5,6],heights=[0.18,1.40],offset=0.055),
               room=dict(query=sorted(cq),gallery=sorted(cg),pilot=['confirm0_00_h018','confirm2_02_h018'],
                         mappings='exact id join',cross=['WWW','AWW','AAA','WAA'],
                         variants=['V00','V10','V01','V11'],fill=[124,116,104],far_gt=10,
                         main='AlexNet/X/V11 minus AlexNet/X/V00',priority=['U-R','N-U','R-C'],
                         expected_full_pairs=[3840,3840],
                         reserved_geometry=sha(R/'room/geometry_holdout_001/poses.json')),
               icl=dict(dev=sorted(frames(icl/'dev_low.json',40)),
                        confirm=sorted(frames(icl/'confirm_low.json',40)),
                        gallery=sorted(frames(icl/'gallery_low.json',96)),
                        budget=[72,254,36],remove=[332,334,342],direct=[329,335,347],angle=[329,334,346],
                        seeds=[13,37,73],threshold=0.95,quota='M36 stratum',optional=[72,272,18]),
               seeds=dict(random='NumPy PCG64',shuffle=918286,selftest=227,holdout=16040,optional=16018),
               external=['hloc:d61b6428484848b501c59c39b903a0fd9552b4bf:netvlad:Pitts30K','OpenIBL if unavailable'],
               tools=['X','SIFT'],pnp=CONFIG,weights=WEIGHTS,ranking='stable descending cosine',
               winner=['-inliers','median_px','current_rank'],top=5,recall=[1,5,10,20,96],
               inclusive=[0.5,30],strict=[0.05,5],severe_exclusive=[1,60],
               extra=dict(limit=1,eligible='C increase, wrong <= base, severe subset',
                          order=['-C','-strict','mean_online_s','name']),
               adopt=dict(frames=40,min_gain=2,min_positive_segments=3,
                          guards='gain > repeat, strict nondecrease, wrong nonincrease, severe subset, dev gain'))
    assert dev['room']['reserved_geometry'] in (D/'protocol.md').read_text()
    return inv,dev


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    for key,payload in zip(('inputs','development'),freeze()):
        path=LOCK/(key+'.json')
        if args.verify or path.exists():
            if read(path) != payload:
                raise ValueError('Frozen parent changed: '+key)
        else:
            write(path,payload)
        print(key,sha(path),fingerprint(payload))


if __name__=='__main__':
    main()
