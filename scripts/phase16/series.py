"""Immutable series registry. Only native inputs, rank order and blind output hashes."""
from pathlib import Path
from scripts.phase12.runtime import read,sha,write,fingerprint
from .ledger import verify
from .decision import decide
from .pairs import load_candidates


def path_signature(p):
    if p.is_file():
        return sha(p)
    return verify(p)['identity']+':'+sha(p.parent/(p.name+'.receipt.json'))


def register(root,tag,scene,split,asset,tool,rank,solved,choice,full,*,check=False):
    ranks=read(rank/'ranks.json')['ranking'] if rank.is_dir() else read(rank)
    if len(ranks)!=40:
        raise ValueError('Incomplete series')
    gallery=sorted({g for v in ranks.values() for g in v})
    if full and (len(gallery)!=96 or any(sorted(v)!=gallery for v in ranks.values())):
        raise ValueError('Full set requires 96 unique eligible IDs')
    # A fixed top-five roster can share a union cache with the self-ranked control.
    bank=load_candidates(solved,set(ranks),set(gallery) if full else {f'g{i:03}_h018' for i in range(96)},full)
    if any((r['scene'],r['split'],r['local_rgb'],r['depth_id'],r['tool'])!=
           (scene,split,asset,asset,tool) for r in bank.values()):
        raise ValueError('Wrong asset, split or tool')
    decide(choice,ranks,bank,check=check)
    paths=[rank,*solved,choice]
    doc=dict(run=root.name,tag=tag,scene=scene,split=split,asset=asset,tool=tool,rank=str(rank),
             solved=list(map(str,solved)),choice=str(choice),full=full,n_pairs=len(bank),
             files={str(p):path_signature(p) for p in paths})
    table=root/'series'/(tag+'.json')
    if check or table.exists():
        if read(table)!=doc:
            raise ValueError('Blind series changed')
    else:
        write(table,doc)
    print('SEALED',tag,fingerprint(doc),flush=True)
    return bank


def inspect_series(path):
    doc=read(path)
    if any(path_signature(Path(p))!=h for p,h in doc['files'].items()):
        raise ValueError('Altered or unsealed series '+str(path))
    return doc
