"""Outer source adapter. Rebind the unsorted score matrix and each native matching stream to receipts."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .commons import K, array_sha, fingerprint, read, sha

REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent / 'fly2twin_work'
R16 = WORK / 'phase16_localization_retrieval'
R17 = WORK / 'phase17_pose_verification'
E = REPO / 'study/phase17/evidence'
HALL = WORK / 'phase15_task_real2sim/room'
ICL = WORK / 'phase14_robot_view/icl/main_001'


@lru_cache(10000)
def file_sha(path):
    return sha(path)


def check_parent(path, lock):
    if lock is not None:
        assert file_sha(path) == lock[str(path.relative_to(WORK))], path


def receipt(directory, lock):
    path = directory.with_suffix('.receipt.json')
    check_parent(path, lock)
    data = read(path)
    assert data['status'] == 'complete' and fingerprint(data['parents']) == data['identity']
    assert fingerprint(data['files']) == data['digest']
    for rel, h in data['files'].items():
        assert file_sha(directory/rel) == h, directory/rel
    return data


def ranking(directory, lock):
    params = receipt(directory, lock)['parents']['params']
    ranked = read(directory/'ranks.json')
    output = directory/'features/result'
    assert ranked['output_sha'] == file_sha(output)
    with output.open('rb') as f:
        matrix = np.load(f, allow_pickle=False)
    qs, gs = sorted(params['q']), sorted(params['g'])
    rng = np.random.default_rng(params['seed'])
    qi = rng.permutation(len(qs))
    gi = rng.permutation([gs.index(key) for key in params['active']])
    assert qi.tolist() == ranked['opaque_q'] and gi.tolist() == ranked['opaque_g']
    assert matrix.shape == (len(qi), len(gi)) and np.isfinite(matrix).all()
    result = {}
    for i, q in enumerate(qi):
        order = np.argsort(-matrix[i], kind='stable')
        names = [gs[gi[j]] for j in order]
        assert ranked['ranking'][qs[q]] == names and ranked['scores'][qs[q]] == matrix[i, order].tolist()
        result[qs[q]] = names[:5]
    return result


def raw_pairs(path, wanted, lock):
    match = receipt(path/'match', lock)
    conf = match['parents']['params']
    historical = (path/'solve.receipt.json').is_file()
    if historical:
        solve = receipt(path/'solve', lock)
        solver = solve['parents']['params']
        assert solver['match'] == match['digest'] and solver['match_identity'] == match['identity']
        assert solver['depth'] == 'A'
    else:
        outer = read(path/'receipt.json')
        assert outer['match'] == match['digest']
        for item in ('pairs.json','pnp/support.jsonl.gz','arrays.npz','match.receipt.json'):
            assert outer['files'][item] == file_sha(path/item)
    assert conf['local_rgb'] == 'A'
    idx = read(path/'match/index.json')
    list_pairs = [(r['q'], r['g']) for r in idx['pairs']]
    assert list(map(tuple, conf['requested'])) == list_pairs and len(set(list_pairs)) == len(list_pairs)
    selected = wanted.intersection(list_pairs)
    if not selected:
        return {}
    out = path/'match/pixels/result'
    assert file_sha(out) == idx['raw'] and idx['output'] == file_sha(path/'match/matches.npz')
    rng = np.random.default_rng(conf['seed'])
    qnames = rng.permutation(sorted({q for q, g in list_pairs})).tolist()
    gnames = rng.permutation(sorted({g for q, g in list_pairs})).tolist()
    perm = rng.permutation(len(list_pairs))
    assert qnames == idx['q'] and gnames == idx['g'] and perm.tolist() == idx['order']
    slots = np.array([[qnames.index(q), gnames.index(g)] for q, g in list_pairs])
    assert slots[perm].tolist() == idx['opaque']
    solved = read(path/('solve/pairs.json' if historical else 'pairs.json'))
    with out.open('rb') as f:
        raw, counts, elapsed, usage = [np.load(f, allow_pickle=False) for _ in range(4)]
        assert not f.read(1) and len(counts) == len(list_pairs) and len(raw) == counts.sum()
    with np.load(path/'match/matches.npz', allow_pickle=False) as filtered:
        assert np.array_equal(filtered['slots'], slots[:, 1])
        chunks = np.split(filtered['points'], filtered['counts'].cumsum()[:-1])
    inv = np.argsort(perm)
    pieces = np.split(raw, counts.cumsum()[:-1])
    result = {}
    for i, (pair, row, item) in enumerate(zip(list_pairs, solved, idx['pairs'], strict=True)):
        if pair not in selected:
            continue
        assert (row['q'], row['g']) == pair
        data = pieces[inv[i]]
        assert array_sha(data) == item['native_sha'] == row['native_sha']
        assert array_sha(chunks[i].astype('<f8')) == item['points_sha'] == row['points_sha']
        assert len(data) == row['raw'] and conf['q'][pair[0]] == row['q_sha']
        assert conf['g'][pair[1]] == row['g_sha']
        if historical:
            assert solver['z'][pair[1]] == row['z_sha']
        result[pair] = (data.copy(), row)
    return result


def old_batch(batch, desc, variant):
    if batch == 'icl':
        folder = R16/'icl'/('reg'+{'AlexNet': 'Alex', 'NetVLAD': 'Net'}[desc]+variant[1:]+'_001')
        return dict(rank=folder/'rank', pair_root=folder, query=ICL/'capture/confirm/data',
                    gallery=ICL/'observe/dev/A_M90/gallery', camera=ICL/'lists/gallery_low.json',
                    scene=ICL/'package/M90/scene')
    assert batch in ('dev', 'confirm')
    folder = R16/'room'/(batch+'_001')
    return dict(rank=folder/'rank'/desc/variant, pair_root=folder/'full',
                query=HALL/'prep_001/capture_001/confirm' if batch == 'dev' else R16/'room/holdout_confirm_001',
                gallery=HALL/'build_001/observe/M90/gallery', camera=HALL/'prep_001/lists/gallery_low.json',
                scene=HALL/'build_001/package/M90/scene')


def prepare(config, queries, tool, destination, lock, name):
    rank = ranking(config['rank'], lock)
    camera = read(config['camera'])
    refs = {r['id']: r for r in camera['frames']}
    assert len(refs) == len(camera['frames']) and camera['K'] == K.tolist() and camera['convention'] == 'opencv_c2w'
    check_parent(config['camera'], lock)
    manifest = config['gallery']/'manifest.json'
    check_parent(manifest, lock)
    local = read(manifest)
    assert file_sha(config['camera']) == local['requests_sha256']
    for asset in ('appearance.png', 'survey_visual.usdc'):
        assert file_sha(config['scene']/asset) == local['model'][asset]
    wanted = {(q, g) for q in queries for g in rank[q]}
    root = config['pair_root']/tool
    folders = sorted(root.glob('shard_*')) if (root/'shard_0').exists() else [root]
    bank = {}
    for shard in folders:
        data = raw_pairs(shard, wanted, lock)
        assert not set(bank).intersection(data)
        bank.update(data)
    assert set(bank) == wanted
    mapping = []
    for q in queries:
        assert q in rank and len(set(rank[q])) == len(rank[q]) == 5
        query = config['query']/'rgb'/(q+'.png')
        check_parent(query, lock)
        path = destination/('case%04d.npz' % (name+len(mapping)))
        raw, dep, poses, expected = [], [], [], []
        for g in rank[q]:
            data, row = bank[q, g]
            z_file = config['gallery']/'z'/(g+'.npy')
            assert file_sha(query) == row['q_sha'] and file_sha(z_file) == row['z_sha']
            assert file_sha(config['gallery']/'rgb'/(g+'.png')) == row['g_sha']
            assert refs[g]['K'] == K.tolist() and row['pose_sha'] == fingerprint(refs[g]['c2w'])
            raw.append(data)
            dep.append(np.load(z_file, allow_pickle=False))
            poses.append(refs[g]['c2w'])
            expected.append(row)
        np.savez(path, points=np.concatenate(raw), counts=np.array([len(a) for a in raw]),
                 z=np.stack(dep), poses=np.array(poses), tool=np.uint8(tool == 'X'))
        mapping.append(dict(packet=path.name, q=q, rgb=str(query), scene=str(config['scene']),
                            top5=rank[q], expected=expected, raw_sha=sha(path)))
    return mapping
