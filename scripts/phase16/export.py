"""Export lightweight, pixel-free measurements and blind artifacts, traceable to each run."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
from statistics import mean
import numpy as np
from scripts.phase12.runtime import REPO,read,sha,write,fingerprint
from .freeze import R,L,F,H,LOCK,D
from .ledger import verify
from .series import inspect_series
from .score import annotation
from .repeat import DIRECT
from .nominate import timings

TABLE=D/'evidence/tables'
BUNDLES=D/'evidence/bundles'
REGRESS=['regAlex00_001','regAlex11_001','regNet00_001','regNet11_001']


def compress(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    encoded=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
    path.write_bytes(gzip.compress(encoded,compresslevel=6,mtime=0))


def csv_table(path,rows):
    import io
    s=io.StringIO()
    out=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    for row in rows:
        out.writerow({k:(json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)
                    if isinstance(v,(list,dict)) else int(v) if type(v)==bool else 'NA' if v is None else v)
                    for k,v in row.items()})
    path.write_bytes(gzip.compress(s.getvalue().encode(),mtime=0) if path.suffix=='.gz' else s.getvalue().encode())


def p95(x):
    return float(np.percentile(x,95)) if x else None


def resources(root):
    result={}
    for source in sorted(root.rglob('audit.json')):
        if source.parent.name not in ('features','pixels','pnp'):
            continue
        r=read(source)
        assert r['exit']==0 and sha(source.parent/'result')==r['sha256']
        peak=next(int(line.split()[-1]) for line in (source.parent/'time').read_text().splitlines()
                  if 'Maximum resident' in line)
        result[str(source.parent.relative_to(root))]=dict(peak_rss_kib=peak,
            seconds=r['seconds'],start=r['started'],end=r['ended'],input_sha=r['input_sha256'],
            result_sha=r['sha256'],trace=sha(source.parent/'opens'),audit=sha(source),pid=r['pid'],
            gpu=r.get('gpu'),weights=r['model'])
    return result


def parents(path):
    rec=verify(path)
    return rec['parents']['params'],dict(stage=str(path),identity=rec['identity'],digest=rec['digest'],
                 worker=rec['pid'],commit=rec['git']['head'],start=rec['started'],end=rec['ended'],
                 bytes=rec['bytes'],seconds=rec['seconds'],receipt=sha(path.parent/(path.name+'.receipt.json')))


def bundle(root):
    tags=sorted((root/'series').glob('*.json'))
    docs=[inspect_series(p) for p in tags]
    if not docs:
        raise ValueError(root)
    scene,split=docs[0]['scene'],docs[0]['split']
    if scene=='room' and split=='confirm':
        from .authorize import complete
        complete(root,{d['tag']:d for d in docs})
        if not all((root/'scored'/d['tag']/'summary.json').exists() for d in docs):
            raise ValueError('Incomplete confirmation scores')
    truth,gal=annotation(scene,split)
    query_ids=sorted(r['id'] for r in read(truth)['frames'])
    gallery_ids=sorted(r['id'] for r in read(gal)['frames'])
    banks={}
    orders={}
    series={}
    query_hash={}
    assets={}
    for d in docs:
        tag=d['tag']
        assert d['scene']==scene and d['split']==split
        path=Path(d['rank'])
        key=str(path.relative_to(root)) if path.is_relative_to(root) else 'fixed_M90'
        if key not in orders:
            if path.is_dir():
                p,proof=parents(path)
                order=read(path/'ranks.json')
                if query_hash and query_hash!=p['q']:
                    raise ValueError('Query changed between groups')
                query_hash=p['q']
                assert sorted(order['ranking'])==query_ids and sorted(p['g'])==gallery_ids
                orders[key]=dict(data=order,inputs=p['g'],model=p['model'],receipt=proof,
                                 algorithm=fingerprint(p['code']))
            else:
                assert sha(path)==read(LOCK/'inputs.json')['files'][str(path)]
                orders[key]=dict(data=dict(ranking=read(path),scores=None,descriptor='fixed_M90',
                    variant='V00'),file=str(path),sha256=sha(path))
        units=[]
        for source in d['solved']:
            solved=Path(source)
            name=str(solved.relative_to(root))
            units.append(name)
            if name in banks:
                continue
            p,proof=parents(solved)
            matched=solved.parent/'match'
            m,mproof=parents(matched)
            assert p['match_identity']==mproof['identity'] and p['match']==mproof['digest']
            assert p['poses']==sha(gal) and d['asset']==m['local_rgb']==p['depth']
            idx=read(matched/'index.json')
            rows=read(solved/'pairs.json')
            asset=assets.setdefault(d['asset'],dict(rgb={},z={}))
            for k in ('rgb','z'):
                for i,h in (m['g'] if k=='rgb' else p['z']).items():
                    assert asset[k].setdefault(i,h)==h
            if query_hash:
                assert all(query_hash[q]==h for q,h in m['q'].items())
            banks[name]=dict(match=mproof,pnp=proof,tool=d['tool'],local=d['asset'],weights=m['model'],
                     params=fingerprint(m['params']),model_load_s=idx['load_s'],gpu_peak_mib=idx['peak_mib'],
                     gpu_reserved_mib=idx['reserved_mib'],code=fingerprint({**m['code'],**p['code']}),
                     pairs=rows)
        choice=Path(d['choice'])
        selection,proof=parents(choice)
        winners=read(choice/'winners.json')
        assert selection['top']=={q:seq[:5] for q,seq in orders[key]['data']['ranking'].items()}
        folder=root/'scored'/tag
        score,award=parents(folder)
        assert score['truth']==sha(truth) and score['series']==sha(root/'series'/(tag+'.json'))
        series[tag]=dict(asset=d['asset'],tool=d['tool'],full=d['full'],n_pairs=d['n_pairs'],
               order=key,banks=units,winners=winners,choice_receipt=proof,scoring_receipt=award,
               selected_sha=selection['top_sha'],series=score['series'],summary=read(folder/'summary.json'),
               rows=read(folder/'queries.json'),latencies=timings(d) if path.is_dir() else {})
    assert sorted(query_hash)==query_ids
    out=dict(scene=scene,split=split,run=root.name,server=str(root),truth=sha(truth),cameras=sha(gal),
             q_rgb=query_hash,local_inputs=assets,orders=orders,banks=banks,series=series,
             workers=resources(root))
    if (root/'blind.json').exists():
        path=root.parent/(root.name+'.launch.json')
        launcher=read(path)
        assert launcher['exit']==0 and launcher['blind']==sha(root/'blind.json')
        out.update(deploy=dict(launch=sha(path),start=launcher['started'],end=launcher['ended'],
             reads=launcher['opened'],blind=read(root/'blind.json'),trace=launcher['trace'],
             gallery=read(root/'gallery/receipt.json')))
    return out


def emit(root):
    b=bundle(root)
    path=BUNDLES/(b['run']+'.json.gz')
    compress(path,b)
    info=dict(scene=b['scene'],split=b['split'],path=path.name,sha256=sha(path),bytes=path.stat().st_size,
              series=len(b['series']),orders=len(b['orders']),banks=len(b['banks']),
              pairs=sum(len(x['pairs']) for x in b['banks'].values()))
    print(root.name,info['series'],'conditions',info['pairs'],'candidates',info['bytes'],'B',flush=True)
    return info


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--only',nargs='+',help='server paths relative to the XVI root')
    args=ap.parse_args()
    if args.only:
        for p in args.only:
            emit(R/p)
        return
    roots=[R/'room'/t for t in ('dev_001','confirm_001',*DIRECT)]
    roots.extend(R/'icl'/t for t in ('localize_001',*REGRESS))
    if (R/'icl/low18_001/series').exists():
        roots.append(R/'icl/low18_001')
    entries={root.name:emit(root) for root in roots}
    truth=R/'room/geometry_holdout_001/poses.json'
    assert sha(truth)==read(LOCK/'confirmation.json')['release']['poses_sha256']
    shutil.copyfile(truth,LOCK/'new_poses.json')
    released=R/'room/holdout_confirm_001'
    write(LOCK/'release.json',dict(receipt=read(released/'release_receipt.json'),
          manifest=read(released/'manifest.json'),rig=read(released/'render_receipt.json'),
          reads=read(released/'reads.json'),all_blind=read(R/'room/confirm_001/all_blind.json')))
    write(BUNDLES/'index.json',dict(format_version=1,runs=entries))


if __name__=='__main__':
    main()
