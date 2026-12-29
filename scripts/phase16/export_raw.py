"""Publish stage file hashes and anonymous matrix checksums from the sealed server inventory.

No score calculation or image export. A later --verify reopens the original files and
requires identical content in the portable index. NumPy is only needed on the server.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .recheck import B, E, digest, fingerprint, load_run, read, require


def manifest(bundle, inventory):
    root = Path(bundle['server'])
    key = str(root.relative_to(inventory['root']))
    ref = inventory['outputs'][key]
    path = Path(ref['manifest'])
    require(ref['path']==str(root) and digest(path)==ref['compressed_sha256'], 'wrong manifest')
    data = read(path)
    require(fingerprint(data)==ref['sha256'] and len(data)==ref['files'], 'invalid inventory')
    return data


def stage_files(root, files, proof):
    stage = Path(proof['stage'])
    receipt = stage.with_name(stage.name+'.receipt.json')

    def validate(path, sha):
        require(files[str(path.relative_to(root))]==[path.stat().st_size,sha] and
                not path.is_symlink() and digest(path)==sha, ('server drift',path))

    validate(receipt, proof['receipt'])
    rec = read(receipt)
    require(rec['status']=='complete' and
            fingerprint(rec['parents'])==rec['identity']==proof['identity'] and
            fingerprint(rec['files'])==rec['digest']==proof['digest'], ('receipt',stage))
    for key, sha in rec['files'].items():
        validate(stage/key,sha)
    return rec['files']


def collect():
    inventory = read(E/'runs.json')
    index = read(B/'index.json')['runs']
    output = {}
    for name in index:
        b = load_run(name,index)
        entries = manifest(b,inventory)
        proofs = [v['receipt'] for v in b['orders'].values() if 'receipt' in v]
        proofs += [v['pnp'] for v in b['banks'].values()]
        proofs += [v[k] for v in b['series'].values() for k in ('choice_receipt','scoring_receipt')]
        for proof in proofs:
            key = proof['stage']
            require(key not in output, ('duplicate stage',key))
            files = stage_files(b['server'],entries,proof)
            result = dict(receipt=proof['receipt'],files=files)
            if 'ranks.json' in files:
                # First array in the original worker stream, BEFORE sorting or ID recovery.
                with (Path(key)/'features/result').open('rb') as f:
                    m = np.load(f,allow_pickle=False)
                require(m.shape==(40,96) and m.dtype==np.dtype('<f4') and np.isfinite(m).all(),key)
                result['matrix_f32_le'] = hashlib.sha256(m.tobytes(order='C')).hexdigest()
            output[key] = result
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--write',action='store_true',help='first export into a new file')
    command.add_argument('--verify',action='store_true',help='read-only server verification')
    opts = parser.parse_args()
    result = collect()
    target = B/'stage_files.json.gz'
    if opts.write:
        data = json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        with target.open('xb') as f:
            f.write(gzip.compress(data,mtime=0))
    require(read(target)==result,'portable stage hashes differ')
    n = sum('matrix_f32_le' in entry for entry in result.values())
    print('PASS',len(result),'stages,',n,'anonymous 40 x 96 matrices,',digest(target))


if __name__=='__main__':
    main()
