"""Export lightweight evidence from complete sealed jobs. No inference and no relabelling."""
from collections import defaultdict
import argparse
import csv
from hashlib import sha256
import gzip
import io
import json
import math
from pathlib import Path
import statistics

import numpy as np

from scripts.phase12.runtime import files,read,sha,write
from .bench import ROOT, PAPER, BUDGET, ICL
from .intake import REF

CASES=[('icl','replay_001','dev','diagnose'),('icl','replay_001','confirm','diagnose'),
       ('icl','acquisition_001','dev','select'),('room','formal_001','confirm','confirm'),
       ('room','repeat_001','confirm','repeat')]
TRANSFER=('icl','transfer_001','confirm','gaussian')
INTERVENTIONS=('native','world','common_A','common_W','fill','blind_only','near','fill_near','grid')
E={'Wfix_SIFT':'E1','M90_SIFT':'E2','Wfix_X':'E3','M90_X':'E4'}
FIELDS=('id','segment','eligible','top1','top5','rank1_failure','state','t','r','strict',
        'severe','rank','selected','estimate','seconds_solve','enough')
ATTEMPT=('rank','g','dist','deg','eligible','co_visible','samples','native','matches','depth','status',
         'ransac_inliers','inliers','inlier_fraction','median_px','state','t','r','strict','severe',
         'judged','correct','precision','q_cells','g_cells','all_q_cells','all_g_cells','border','missing',
         'edge','outside','occluded','conflict','seconds_match','match_sha','index_sha','estimate_c2w')


def compact(v):
    if isinstance(v,(list,dict)):
        return json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if isinstance(v,bool):
        return int(v)
    return v


def table(out,rows):
    assert rows, out
    fields=list(dict.fromkeys(k for r in rows for k in r))
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows({k:compact(v) for k,v in row.items()} for row in rows)
    data=stream.getvalue().encode()
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(gzip.compress(data,compresslevel=7,mtime=0) if out.suffix=='.gz' else data)


def rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def receipt(root,node):
    path=root/'receipts'/(node+'.json')
    obj=read(path)
    assert obj['status']=='complete' and obj['files']==files(root/node), path
    return obj


def datahash(pairs):
    return sha256(pairs.astype('<f8').tobytes()).hexdigest()


def export_one(key,records):
    scene,run,split,phase=key
    root=ROOT/scene/run/split
    jobs=read(root/(phase+'_jobs.json'))
    identity=dict(scene=scene,run=run,split=split,phase=phase)
    assert all(jobs[k]==v for k,v in identity.items())
    for p in sorted((root/'rank').glob('*/ranks.json')):
        count=receipt(root,'rank/'+p.parent.name)
        ranks=read(p)
        for q,order in sorted(ranks['ranking'].items()):
            records['ranks'].append(dict(**identity,asset=p.parent.name,id=q,ranking=' '.join(order),
                empty=' '.join(ranks['empty']),sha256=sha(p),total_s=count['seconds']))
    for job in jobs['jobs']:
        tag=job['label']
        path=root/'scored'/phase/tag
        index=Path(job['match'])
        sol=Path(job['solution'])
        assert index==root/'match'/tag and sol.parent.parent==root
        match=receipt(root,'match/'+tag)
        solution=receipt(root,sol.parent.name+'/'+tag)
        meta=receipt(root,f'scored/{phase}/{tag}')
        idx=read(index/'index.json')
        seal=read(sol/'seal.json')
        assert seal['matches']==sha(index/'index.json') and seal['output']==sha(sol/'pnp/result')
        assert sha(index/'matches.npz')==idx['matches_sha'] and sha(index/'pixels/result')==idx['raw_sha']
        assert len(idx['hashes'])==len(idx['native'])==200
        flags=INTERVENTIONS if job['intervene'] else ('native',)
        assert tuple(seal['modes'])==flags
        info=dict(**identity,tag=tag,experiment=E.get(tag,''),ordering=job['order'],rgb=job['asset'],
                  tool=job['tool'],base_z=job['depth'],version=meta['git']['head'])
        grids={}
        if 'grid' in flags:
            with np.load(index/'matches.npz') as data:
                points,counts,mask=(data[k] for k in ('points','counts','grid'))
            bounds=np.r_[0,counts.cumsum()]
            for i,q in enumerate(idx['q']):
                for j in range(5):
                    k=i*5+j
                    s=slice(bounds[k],bounds[k+1])
                    assert datahash(points[s])==idx['hashes'][k]
                    grids[q,j+1]=datahash(points[s][mask[s]])
        records['lineage'].append(dict(**info,query_rgb=match['inputs'][str(Path(jobs['query'])/'rgb')],
           bank_rgb=next(v for k,v in match['inputs'].items()
                         if k.endswith('/rgb') and k!=str(Path(jobs['query'])/'rgb')),
           bank_z=next(v for k,v in solution['inputs'].items() if k.endswith('/z')),
           query_world_z=meta['inputs'][str(Path(jobs['query'])/'z')],
           gallery_world_z=meta['inputs'][str(Path(jobs['world'])/'z')],
           poses=seal['gallery'],fixed=sha(root/'fixed.json'),raw_pairs=idx['raw_sha'],filtered_pairs=idx['matches_sha'],
           match_index=sha(index/'index.json'),solver_output=seal['output'],judgements=meta['digest'],
           match_identity=match['identity'],solver_identity=solution['identity'],score_identity=meta['identity'],
           match_end=idx['sealed'],solve_start=solution['started'],solve_end=seal['utc'],score_start=meta['started'],
           load_s=idx['load_s'],peak_mib=idx['peak_mib'],reserved_mib=idx['reserved_mib'],
           match_wall_s=match['seconds'],solve_all_modes_wall_s=solution['seconds'],judge_all_modes_wall_s=meta['seconds']))
        for mode in flags:
            batch=read(path/(mode+'.json'))
            assert len(batch)==40 and sum(len(r['attempts']) for r in batch)==200
            for r in batch:
                q=r['id']
                item=dict(**info,mode=mode,**{k:r[k] for k in FIELDS})
                item['seconds_match']=sum(a['seconds_match'] for a in r['attempts'])
                item['seconds_local']=item['seconds_match']+r['seconds_solve']
                item['source_sha256']=meta['files'][mode+'.json']
                records['queries'].append(item)
                for a in r['attempts']:
                    rank=a['rank']
                    k=5*idx['q'].index(q)+rank-1
                    assert idx['hashes'][k]==a['match_sha']
                    assert idx['g'][idx['slots'][k//5][k%5]]==a['g']
                    one=dict(**identity,tag=tag,mode=mode,version=info['version'],id=q,segment=r['segment'],
                             **{k:a.get(k) for k in ATTEMPT},
                             used_sha=grids[q,rank] if mode=='grid' else a['match_sha'])
                    records['attempts'].append(one)


def retrieval_regions(out,data):
    """Descriptive strata only. These labels never enter a worker."""
    maps,failed={},[]
    for item in data['attempts']:
        if item['mode']!='native':
            continue
        scene,split=item['scene'],item['split']
        if (scene,split) not in maps:
            folder=(REF if scene=='icl' else PAPER/'room')/'lists'
            cameras=read(folder/(split+'_low.json'))['frames']+read(folder/'gallery_low.json')['frames']
            reference=read(folder/('build.json' if scene=='icl' else 'confirm_low.json'))['frames']
            def zone(p):
                near=min(reference,key=lambda r:math.dist(p['base_xy_m'],r['base_xy_m']))
                return ('island' if near['segment']=='island' else 'main') if scene=='icl' else near['segment']
            maps[scene,split]={p['id']:zone(p) for p in cameras}
        zones=maps[scene,split]
        a,b=zones[item['id']],zones[item['g']]
        if item['rank']==1 or not item['eligible']:
            row={k:item[k] for k in ('scene','run','split','tag','segment','id','rank','g','eligible','dist','deg','co_visible')}
            failed.append(dict(**row,q_zone=a,g_zone=b,cross=int(a!=b),
                wrong_heading_near=int(item['dist']<=.5 and item['deg']>30)))
    table(out/'retrieval.csv.gz',failed)
    groups=defaultdict(list)
    for r in failed:
        if r['rank']==1:
            groups[tuple(r[k] for k in ('scene','run','split','tag'))].append(r)
    summary=[]
    for (scene,run,split,tag),rr in groups.items():
        assert len(rr)==40
        summary.append(dict(scene=scene,run=run,split=split,tag=tag,queries=len(rr),
            top1=sum(r['eligible'] for r in rr),other_zone=sum(r['cross'] for r in rr),
            wrong_heading_near=sum(r['wrong_heading_near'] for r in rr),no_visible_sample=sum(not r['co_visible'] for r in rr),
            other_ids=' '.join(r['id'] for r in rr if r['cross']),heading_ids=' '.join(
            r['id'] for r in rr if r['wrong_heading_near'])))
    table(out/'retrieval_summary.csv',summary)


def export_bands(out,builds):
    bands=[]
    def add(scene,run,raw):
        for r in raw:
            if r['height_cm'] not in ('18','140') or r['run']!=run or r['band'] not in ('lt05','sensor','long'):
                continue
            if run=='main_001' and (r['split'] not in ('dev','confirm') or r['asset'] not in ('A_H','A_M36','A_M90')):
                continue
            bands.append({**r,'scene':scene,'asset':r['asset'].removeprefix('A_')})
    add('icl','main_001',rows(REF/'evidence/tables/bands.csv'))
    for scene,run,arms in builds:
        for arm in arms:
            add(scene,run,rows(ROOT/scene/run/'quality'/arm/'bands.csv'))
    groups=defaultdict(list)
    for r in bands:
        groups[tuple(r[k] for k in ('scene','run','split','asset','height_cm','band'))].append(r)
    output=[]
    for key,rr in groups.items():
        assert len(rr)==40
        sums={k:sum(int(x[k]) for x in rr) for k in ('reference','good05','good','missing','excess')}
        assert sums['reference']==sums['good']+sums['missing']+sums['excess']
        output.append(dict(zip(('scene','run','split','asset','height_cm','band'),key))|
            dict(**sums,pixel_q20=sums['good']/sums['reference'] if sums['reference'] else None))
    table(out/'range.csv',output)
    table(out/'bands.csv.gz',bands)


def export_quality(out,only):
    cols=('height_cm','segment','id','status','reference','good05','good','missing','excess','paired',
          'mae_m','p90_m','psnr_db','lpips','target_sha256','z_sha256')
    combined=[]
    def push(scene,run,r):
        if r['height_cm'] not in ('18','140'):
            return
        combined.append(dict(scene=scene,run=run,split=r['split'],asset=r['asset'].removeprefix('A_'),
                             **{k:r[k] for k in cols}))
    for r in rows(REF/'evidence/tables/frames.csv'):
        if r['run']=='main_001' and r['split'] in ('dev','confirm') and r['asset'] in ('A_H','A_M36','A_M90'):
            push('icl','main_001',r)
    builds=[('icl','build_001',BUDGET)]
    if not only:
        builds.extend([('room','build_001',['H','M36','M90']),('room','rebuild_001',['M90'])])
    for scene,run,arms in builds:
        for arm in arms:
            source=ROOT/scene/run/'quality'/arm/'frames.csv'
            for r in rows(source):
                assert (r['run'],r['scene'],r['asset'])==(run,'icl' if scene=='icl' else 'kings_hall','A_'+arm)
                push(scene,run,r)
    export_bands(out,builds)
    table(out/'frames.csv.gz',combined)
    groups=defaultdict(list)
    for r in combined:
        for segment in (r['segment'],'all'):
            groups[r['scene'],r['run'],r['split'],r['asset'],r['height_cm'],segment].append(r)
    summary=[]
    for (scene,run,split,asset,height,segment),rr in groups.items():
        assert len(rr)==(40 if segment=='all' else 10)
        assert all(r['status'] in ('PASS','EMPTY') and int(r['reference'])>0 for r in rr)
        total=lambda col:sum(int(r[col]) for r in rr)
        avg=lambda col:statistics.mean(float(r[col]) for r in rr)
        frac=lambda col:statistics.mean(int(r[col])/int(r['reference']) for r in rr)
        summary.append(dict(scene=scene,run=run,split=split,asset=asset,height_cm=height,segment=segment,n=len(rr),
            q05=frac('good05'),q20=frac('good'),missing=frac('missing'),psnr=avg('psnr_db'),lpips=avg('lpips'),
            pixels=total('reference'),pixel_q05=total('good05')/total('reference'),
            pixel_q20=total('good')/total('reference'),pixel_missing=total('missing')/total('reference'),
            empty=sum(r['status']=='EMPTY' for r in rr)))
    table(out/'quality.csv',summary)


def main(out,icl_only=False,transfer=False):
    data=defaultdict(list)
    for key in (CASES[:3] if icl_only else CASES)+([TRANSFER] if transfer else []):
        export_one(key,data)
        print(*key,len(data['queries']),len(data['attempts']),flush=True)
    export_quality(out,icl_only)
    retrieval_regions(out,data)
    for name,values in data.items():
        table(out/(name+('.csv.gz' if name in ('attempts','queries','ranks') else '.csv')),values)
    # Browsable projections. Full matrices, lineage and all interventions are in the gzip tables.
    for name,columns in [('queries','scene run split tag id segment eligible top1 top5 state t r strict severe rank selected enough seconds_local'),
                         ('attempts','scene run split tag id rank g eligible native matches depth status ransac_inliers inliers state judged correct q_cells g_cells')]:
        table(out/(name+'_native.csv'),[{k:r[k] for k in columns.split()} for r in data[name] if r['mode']=='native'])
    case=read(ROOT/'icl/cases_001/cases.json')
    write(out/'traces.json',case)
    print('wrote',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--icl-only',action='store_true')
    p.add_argument('--transfer',action='store_true')
    main(**vars(p.parse_args()))
