"""Independently inventory the complete ICL rosters, source bytes, scene files and RGB/z.

Offline provenance only. The portable solver index still contains just the actual top-5 union.
"""
import gzip
import hashlib
import json
from pathlib import Path

from .recheck import B, OLD, S, LOCK, digest, fingerprint, read, require


def selection_files(r, previous):
    inputs = read(LOCK/'inputs.json')['icl_build']['sha256']
    selected = {}
    for roster, root in [(OLD/'selection/icl/groups.json', previous/'icl/build_001'),
                         (S/'groups.json', r/'icl/build_001'),
                         (S/'groups_quota36.json', r/'icl/build_quota36_001'),
                         (S/'groups_quota18.json', r/'icl/build_quota18_001')]:
        for group, ids in read(roster).items():
            if group == 'T36' and root == previous/'icl/build_001':
                continue
            build = root/'inputs'/group
            observations = root/'observe'/group/'gallery'
            scene = root/'package'/group/'scene'
            source = read(build/'manifest.json')
            require([x['id'] for x in source['frames']] == ids, ('mixed acquisitions', group))
            hashes = {}
            for x in source['frames']:
                for key in ('rgb','depth'):
                    path = f"{key}/{x['id']}.png"
                    actual = hashes[path] = digest(build/path)
                    require(actual==inputs[path]==x['sha256'][key], (group,path))
            gallery = read(observations/'manifest.json')
            require(gallery['asset']=='A_'+group and len(gallery['frames'])==96 and
                    gallery['total']==96 and not gallery['errors'], group)
            for name, h in gallery['model'].items():
                require(digest(scene/name)==h, ('scene inconsistency', group, name))
            outputs = {'rgb':{}, 'z':{}}
            for x in gallery['frames']:
                for key,ext in (('rgb','.png'), ('z','.npy')):
                    path = observations/key/(x['id']+ext)
                    actual = outputs[key][x['id']] = digest(path)
                    require(actual==x[key+'_sha256'], ('gallery file changed',path))
            selected[group] = dict(root=str(root), sources_sha=fingerprint(hashes),
                inputs=digest(build/'manifest.json'), membership=fingerprint(ids),
                scene=gallery['model'], manifest=digest(observations/'manifest.json'),
                camera_sha=gallery['requests_sha256'], gallery=outputs)
            print(group, len(hashes), 'inputs,', len(outputs['rgb']), 'gallery pairs', flush=True)
    return selected


def main():
    r = Path(read(B/'dev_001.json.gz')['server']).parents[1]
    previous = Path(read(LOCK/'inputs.json')['room_A']['root']).parents[4]
    require(r.name=='phase16_localization_retrieval' and previous.name=='phase15_task_real2sim',
            ('unexpected inventory roots', r, previous))
    for n in (36,18):
        seal = read(S/f'seal_quota{n}.json')
        for filename, h in sorted(seal['products'].items()):
            if not filename.endswith('.csv'):
                continue
            source = r/f'icl/select_quota{n}_001/choose'
            raw = (source/'primary'/filename).read_bytes()
            require(hashlib.sha256(raw).hexdigest()==h and
                    digest(source/'hidden_absent'/filename)==h, filename)
            (S/(filename+'.gz')).write_bytes(gzip.compress(raw, mtime=0))
    catalog = selection_files(r, previous)
    (S/'source_index.json.gz').write_bytes(gzip.compress(
        json.dumps(catalog, sort_keys=True, separators=(',',':')).encode(), mtime=0))


if __name__=='__main__':
    main()
