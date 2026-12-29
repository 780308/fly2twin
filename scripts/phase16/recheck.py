"""Offline, standard-library verification from IDs, rankings, raw poses and frozen inputs.

No import from the solver or scoring implementation. Run from an extracted Git archive.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,median
import struct

REPO=Path(__file__).resolve().parents[2]
P=REPO/'study/phase16'
E=P/'evidence'
LOCK=E/'locks'
B=E/'bundles'
S=E/'selection'
TABLE=E/'tables'
OLD=REPO/'study/phase15/evidence'
BASE='AlexNet_V00_A_X'
PRIMARY='AlexNet_V11_A_X'
EXTRA='NetVLAD_V11_A_X'
K=[[420.,0.,319.5],[0.,420.,239.5],[0.,0.,1.]]
KS=(1,5,10,20,96)


def require(condition,detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def unique(items):
    result={}
    for k,v in items:
        require(k not in result,('duplicate JSON key',k))
        result[k]=v
    return result


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:
        return json.load(f,object_pairs_hook=unique)


def table(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def meta(name):
    return read(LOCK/(name+'.json'))


@lru_cache(maxsize=1)
def station_sources():
    return read(S/'source_index.json.gz')


@lru_cache(maxsize=1)
def stage_files():
    return read(B/'stage_files.json.gz')


def verify_payload(proof,filename,value):
    """Reproduce the exact bytes of the pre-export JSON, including all rejected pairs."""
    entry=stage_files()[proof['stage']]
    require(entry['receipt']==proof['receipt'] and fingerprint(entry['files'])==proof['digest'],
            ('wrong stage receipt',proof['stage']))
    raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    require(hashlib.sha256(raw).hexdigest()==entry['files'][filename],
            ('inconsistent '+filename,proof['stage']))


def valid_pose(p):
    if len(p)!=4 or any(len(row)!=4 or not all(map(math.isfinite,row)) for row in p):
        return False
    a,b,c,_=p
    if p[-1]!=[0,0,0,1]:
        return False
    err=max(abs(sum(p[i][k]*p[j][k] for k in range(3))-(i==j)) for i in range(3) for j in range(3))
    det=sum(a[i]*(b[(i+1)%3]*c[(i+2)%3]-b[(i+2)%3]*c[(i+1)%3]) for i in range(3))
    return err<1e-6 and abs(det-1)<1e-6


def deviation(p,t):
    translation=math.dist([r[-1] for r in p[:3]],[r[-1] for r in t[:3]])
    cosine=(sum(p[i][j]*t[i][j] for i in range(3) for j in range(3))-1)*.5
    return translation,math.degrees(math.acos(max(-1,min(1,cosine))))


def grade(p,t):
    if p is None:
        return 'NO_POSE',False,False,None,None
    require(valid_pose(p),'invalid pose')
    metres,degrees=deviation(p,t)
    return ('CORRECT' if metres<=.5 and degrees<=30 else 'WRONG',
            metres<=.05 and degrees<=5,metres>1 or degrees>60,metres,degrees)


def frames(path,n,d):
    require(digest(path)==d,('wrong camera list',path))
    doc=read(path)
    require(doc['convention']=='opencv_c2w' and doc['K']==K and doc['unit']=='metre'
            and doc['pixel_centres']=='integer',path)
    fs={r['id']:r for r in doc['frames']}
    require(len(fs)==len(doc['frames'])==n and all(r['K']==K and r['height_m']==.18 and
            (r['width'],r['height'])==(640,480) and valid_pose(r['c2w']) for r in fs.values()),path)
    return fs


def calibration(b):
    scene,split=b['scene'],b['split']
    if scene=='room':
        d=REPO/'study/phase15/room/lists'
        qpath=d/'confirm_low.json' if split=='dev' else LOCK/'new_poses.json'
    else:
        require(scene=='icl',scene)
        d=REPO/'study/phase14/lists'
        qpath=d/(split+'_low.json')
    q=frames(qpath,40,b['truth'])
    g=frames(d/'gallery_low.json',96,b['cameras'])
    require(sorted(Counter(r['segment'] for r in q.values()).values())==[10]*4,'segment counts')
    require(sorted(g)==meta('development')[scene]['gallery'],'gallery IDs')
    require(sorted(q)==(meta('confirmation')['ids'] if scene=='room' and split=='confirm'
                         else meta('development')[scene]['query' if scene=='room' else split]),'query IDs')
    if scene=='room' and split=='confirm':
        require(b['truth']==meta('confirmation')['release']['poses_sha256'],'holdout roster changed')
        hashes={r['id']:r['sha256']['rgb'] for r in meta('release')['manifest']['frames']}
    else:
        name='room_q' if scene=='room' else ('icl_q' if split=='dev' else 'icl_regression')
        hashes={i:meta('inputs')[name]['sha256']['rgb/'+i+'.png'] for i in q}
    require(hashes==b['q_rgb'],'wrong RGB roster')
    return q,g


def check_order(b,key,o,q,g):
    data=o['data']
    ranks=data['ranking']
    require(set(ranks)==set(q),'wrong query names')
    if key=='fixed_M90':
        fixed=defaultdict(list)
        for query,position,ref in read(OLD/'locks/frozen_pairs.json')['dev']:
            require(position==len(fixed[query])+1,'bad fixed pair')
            fixed[query].append(ref)
        require(b['scene']=='icl' and b['split']=='dev' and ranks==fixed and data['scores'] is None,key)
        return
    desc,variant=data['descriptor'],data['variant']
    require(o['model']==meta('confirmation')['models'][desc],'wrong descriptor')
    active=data['active']
    require(sorted(active)==sorted(g) and data['empty']==[],'gallery eligibility changed')
    require(sorted(data['opaque_q'])==list(range(40)) and set(data['scores'])==set(q),'query permutation')
    require(sorted(data['opaque_g'])==list(range(96)),'gallery permutation')
    perm=[sorted(g)[j] for j in data['opaque_g']]
    require(sorted(perm)==sorted(active),'gallery permutation')
    if b['scene']=='room':
        require(o['inputs']==meta('confirmation')['rank_rgb'][variant],('retrieval bytes',key))
    elif b['split']=='dev':
        require(desc=='AlexNet' and variant=='V00','ICL station intervention mixed with retrieval')
        require(o['inputs']==station_sources()[key.split('/')[0]]['gallery']['rgb'],'wrong station gallery')
    elif 'deploy' in b:
        mapping={r['id']:r['retrieval_rgb_sha256'][variant] for r in b['deploy']['gallery']['frames']}
        require(o['inputs']==mapping,'ICL gallery variant changed')
    if desc=='AlexNet':
        require(data['self_test']==[len(active)]*2,'AlexNet self-test')
    # Invert both anonymous permutations. Sorted scores alone cannot detect a
    # different ID assigned to a low-scoring rank outside the Top 5.
    original=hashlib.sha256()
    names=sorted(q)
    for j in data['opaque_q']:
        name=names[j]
        r=ranks[name]
        scores=data['scores'][name]
        require(sorted(r)==sorted(active) and len(scores)==len(r) and
                all(math.isfinite(x) and abs(x)<=1.00001 for x in scores),key)
        lookup=dict(zip(r,scores))
        require(r==sorted(perm,key=lambda x:-lookup[x]),('not stable cosine order',key,name))
        original.update(struct.pack('<96f',*(lookup[i] for i in perm)))
    entry=stage_files()[o['receipt']['stage']]
    require(entry['matrix_f32_le']==original.hexdigest() and
            entry['files']['features/result']==data['output_sha'],('inconsistent cosine matrix',key))
    verify_payload(o['receipt'],'ranks.json',data)


def validate_support(row):
    """Independent replay of the legacy 12-match, 25% and 3-pixel acceptance rules."""
    require(all(type(row[k]) is int for k in ('raw','matches','depth')) and
            0<=row['depth']<=row['matches']<=row['raw'] and
            (row['tool']!='X' or row['matches']<=2048),'bad correspondence counts')
    status=row['status']
    n=row['depth']
    fields={'inliers','ransac_inliers','inlier_fraction','median_px','estimate_c2w'}
    expected=set()
    failure=('inconsistent refusal',row['q'],row['g'],status)
    if row['matches']<12:
        require(status=='INSUFFICIENT_MATCHES',failure)
    elif n<12:
        require(status=='INSUFFICIENT_DEPTH_MATCHES',failure)
    elif status not in ('RANSAC_FAILED','OPENCV_SOLVER_ERROR','NONFINITE_POSE'):
        require(status in ('INSUFFICIENT_RANSAC_INLIERS','INSUFFICIENT_REFINED_INLIERS','SOLVED'),
                failure)
        threshold=max(12,n/4)
        expected.add('ransac_inliers')
        trial=row.get('ransac_inliers')
        require(type(trial) is int and 0<=trial<=n and
                (trial<threshold)==(status=='INSUFFICIENT_RANSAC_INLIERS'),failure)
        if trial>=threshold:
            expected.update(('inliers','inlier_fraction'))
            final=row.get('inliers')
            require(type(final) is int and 0<=final<=n and row.get('inlier_fraction')==final/n and
                    (final>=threshold)==(status=='SOLVED'),failure)
            if status=='SOLVED':
                expected.update(('median_px','estimate_c2w'))
                require(valid_pose(row['estimate_c2w']) and 0<=row['median_px']<=3,'invalid pose support')
    require(fields.intersection(row)==expected,failure)


def validate_bank(b,part,g):
    rows=part['pairs']
    pairs={}
    local=part['local']
    model=meta('confirmation')['models'][part['tool']]
    require(part['weights']==model,'model')
    source=b['local_inputs'][local]
    if b['scene']=='room':
        original=meta('confirmation')['local'][local]
        require(all(original[k][i]==v for k,files in source.items() for i,v in files.items()),'RGB/z switch')
    elif b['split']=='dev':
        ref=station_sources()[local]
        require(ref['camera_sha']==b['cameras'] and
                all(ref['gallery'][k][i]==v for k,files in source.items() for i,v in files.items()),
                'station local inputs differ from reopened scene')
    if b['scene']=='icl' and (local=='A' or 'icl_'+local in meta('inputs')):
        source_name='icl_'+local
        for key,ext in [('rgb','.png'),('z','.npy')]:
            require(all(meta('inputs')[source_name]['sha256'][key+'/'+i+ext]==h
                        for i,h in source[key].items()),('ICL source',local,key))
    for row in rows:
        q,i=row['q'],row['g']
        require((q,i) not in pairs,('repeated candidate',q,i))
        require((row['scene'],row['split'],row['local_rgb'],row['depth_id'],row['tool'])==
                (b['scene'],b['split'],local,local,part['tool']),'wrong pair type')
        require(row['q_sha']==b['q_rgb'][q] and row['g_sha']==source['rgb'][i] and
                row['z_sha']==source['z'][i] and row['pose_sha']==fingerprint(g[i]['c2w']) and
                row['K_sha']==fingerprint(K),('wrong parent',q,i))
        require((row['model'],row['code_sha'],row['params_sha'])==(model,part['code'],part['params']),
                'changed solver')
        validate_support(row)
        pairs[q,i]=row
    return pairs


def first_match(order,valid):
    return next((i for i,g in enumerate(order,1) if g in valid),None)


def combine(parts,keys,qs,gs,full):
    merged={}
    for k in keys:
        for key,val in parts[k].items():
            require(key not in merged,('duplicate across shards',key))
            merged[key]=val
    if full:
        require(set(merged)=={(q,g) for q in qs for g in gs},'full grid missing/extra pair')
    return merged


def exact_u(rows):
    if not rows or any(r['U'] is None for r in rows):
        raise ValueError('U unavailable without a complete candidate grid')
    return sum(r['U'] for r in rows)


def count(rows):
    states=Counter(r['state'] for r in rows)
    n=len(rows)
    c=states['CORRECT']
    recall=sum(r['R'] for r in rows)
    u=exact_u(rows) if all(r['U'] is not None for r in rows) else None
    require(c+states['WRONG']+states['NO_POSE']==n and c<=recall and
            (u is None or recall<=u<=n),'state conservation')
    return dict(N=n,U=u,R=recall,C=c,wrong=states['WRONG'],no_pose=states['NO_POSE'],failed=0,
        severe=sum(r['severe'] for r in rows),strict=sum(r['strict'] for r in rows),
        losses=None if u is None else [n-u,u-recall,recall-c,c],
        geometric1=sum(r['geometric1'] for r in rows),geometric5=sum(r['geometric5'] for r in rows),
        recall={str(k):sum(1 for r in rows if r['first_correct'] and r['first_correct']<=k)
                for k in KS if k<=5 or u is not None},
        wrong_ids=[r['q'] for r in rows if r['state']=='WRONG'],
        severe_ids=[r['q'] for r in rows if r['severe']])


def evaluate(b,tag,series,pairs,qs,gs):
    full=series['full']
    order=b['orders'][series['order']]['data']
    ranks=order['ranking']
    winners=series['winners']
    if b['scene']=='room' or b['split']=='confirm':
        require(tag=='_'.join([order['descriptor'],order['variant'],series['asset'],series['tool']]),tag)
        expected=b['run'] in ('dev_001','confirm_001') and series['asset']=='A'
        require(full==expected,('bad coverage declaration',tag))
    else:
        require(tag==series['asset']+('_fixed' if series['order']=='fixed_M90' else '_own') and
                series['tool']=='X' and not full,tag)
        require(series['order'] in ('fixed_M90',series['asset']+'/rank'),'different ICL self-rank')
    for k in series['banks']:
        p=b['banks'][k]
        require(p['tool']==series['tool'] and p['local']==series['asset'],'matcher or asset changed')
    require(len(pairs)==series['n_pairs'] and set(winners)==set(qs),'missing decision inputs')
    if not full and len(pairs)!=200:
        require(b['scene']=='icl' and b['split']=='dev','unplanned partial set')
    reported={r['q']:r for r in series['rows']}
    require(len(reported)==len(series['rows'])==40,tag)
    five_all=[]
    rows=[]
    for q in sorted(qs):
        truth=qs[q]['c2w']
        ranking=ranks[q]
        require(len(set(ranking))==len(ranking)>=5,'not five distinct references')
        five=[pairs[q,g] for g in ranking[:5]]
        five_all.append(five)
        contenders=sorted(((-a['inliers'],a['median_px'],j) for j,a in enumerate(five)
                           if a['status']=='SOLVED'))
        selected=contenders[0][2]+1 if contenders else 0
        candidate=five[selected-1] if selected else {}
        est=candidate.get('estimate_c2w')
        w=winners[q]
        require((w['chosen'],w['g'],w['status'],w['estimate_c2w'])==
                (selected,candidate.get('g'),candidate.get('status','NO_POSE'),est),('wrong winner',q))
        state,precise,severe,t,r=grade(est,truth)
        tested=ranking if full else ranking[:5]
        fits={g:grade(pairs[q,g].get('estimate_c2w'),truth) for g in tested}
        good={g for g,x in fits.items() if x[0]=='CORRECT'}
        strict={g for g,x in fits.items() if x[1]}
        eligible=set()
        for g,f in gs.items():
            m,a=deviation(f['c2w'],truth)
            if m<=.50 and a<=30:
                eligible.add(g)
        in5=good.intersection(ranking[:5])
        u=bool(good) if full else None
        recalled=bool(in5)
        c=state=='CORRECT'
        loss='C' if c else 'R-C' if recalled else ('U-R' if u else 'N-U') if full else None
        row=dict(q=q,segment=qs[q]['segment'],chosen=selected,g=candidate.get('g'),
                 estimate_c2w=est,status=candidate.get('status','NO_POSE'),state=state,
                 strict=precise,severe=severe,U=u,R=recalled,C=c,loss=loss,
                 U_strict=bool(strict) if full else None,R_strict=bool(strict.intersection(ranking[:5])),
                 first_geo=first_match(ranking,eligible),first_correct=first_match(tested,good),
                 geometric1=ranking[0] in eligible,geometric5=bool(eligible.intersection(ranking[:5])),
                 geo_n=len(eligible),good_n=len(good) if full else None,good5=len(in5),
                 first_geo_id=next((g for g in ranking if g in eligible),None),
                 first_correct_id=next((g for g in tested if g in good),None))
        for k,v in row.items():
            require(v==reported[q][k],('inconsistent derived field',tag,q,k,v,reported[q][k]))
        for k,v,eps in [('t',t,1e-10),('r',r,3e-6)]:
            require((reported[q][k] is None if v is None else abs(reported[q][k]-v)<=eps),(tag,q,k,v))
        row.update(t=t,r=r)
        rows.append(row)
    require(fingerprint(five_all)==series['selected_sha'],('different top five',tag))
    summary=count(rows)
    require(summary==series['summary'],('mismatched summary',tag,summary))
    return dict(summary=summary,rows=rows)


def check_bundle(b):
    q,g=calibration(b)
    for key,o in b['orders'].items():
        check_order(b,key,o,q,g)
    parts={k:validate_bank(b,v,g) for k,v in b['banks'].items()}
    computed={}
    invariant={}
    used=defaultdict(set)
    for tag,s in b['series'].items():
        merged=combine(parts,s['banks'],q,g,s['full'])
        z=evaluate(b,tag,s,merged,q,g)
        verify_payload(s['choice_receipt'],'winners.json',s['winners'])
        verify_payload(s['scoring_receipt'],'queries.json',s['rows'])
        verify_payload(s['scoring_receipt'],'summary.json',s['summary'])
        computed[tag]=z
        if s['full']:
            scores=[(x['U'],x['good_n'],x['U_strict']) for x in z['rows']]
            require(invariant.setdefault(s['tool'],scores)==scores,'U varies by retrieval')
        else:
            require(z['summary']['U'] is None,'partial U')
            rank=b['orders'][s['order']]['data']['ranking']
            for name in s['banks']:
                used[name].update((k,i) for k,r in rank.items() for i in r[:5])
    for name,keys in used.items():
        require(set(parts[name])==keys,('unplanned or omitted top-five pair',name))
    for part in b['banks'].values():
        verify_payload(part['pnp'],'pairs.json',part['pairs'])
    return computed


def check_budget(include18):
    manifest=read(OLD/'tables/selector_input.json')
    pool=manifest['sites']
    stations={r['site']:r for r in pool}
    scouts={r['id'] for r in manifest['scouts']}
    withheld={v.split('_')[0] for v in scouts}
    require(len(stations)==len(pool)==362 and len(scouts)==72,'station count')
    quota=Counter(stations[k]['stratum'] for k in manifest['fixed_m36_sites'])
    require(len(quota)==36 and set(quota.values())=={1},'historical quota')
    old=OLD/'selection/icl'
    sources=[(old/'groups.json',old/'selected_sites.json',old/'acquisition_order.json',36),
             (S/'groups.json',S/'selected_sites.json',S/'acquisition_order.json',36),
             (S/'groups_quota36.json',S/'sites_quota36.json',S/'order_quota36.json',36)]
    if include18:
        sources.append((S/'groups_quota18.json',S/'sites_quota18.json',S/'order_quota18.json',18))
    chosen={}
    for membership,sites,order,number in sources:
        grouped,lists,acquired=map(read,(membership,sites,order))
        require(set(grouped)==set(lists)==set(acquired),'budget roster')
        for group,ids in grouped.items():
            low=set(lists[group])
            require(not (low&withheld) and len(low)==len(lists[group])==number,group)
            expected=[r['low' if r['site'] in low else 'high']['id'] for r in pool]
            require(expected==ids and len(set(ids))==len(ids)==362,'input sequence '+group)
            ref=station_sources()[group]
            pool_hash=meta('inputs')['icl_build']['sha256']
            paths=[key+'/'+i+'.png' for i in ids for key in ('rgb','depth')]
            require(ref['membership']==fingerprint(ids) and
                    ref['sources_sha']==fingerprint({k:pool_hash[k] for k in paths}),
                    ('station sources',group))
            require(acquired[group]==[i for i in ids if i in scouts]+[i for i in ids if i not in scouts],
                    'scout ordering '+group)
            require(len(scouts.intersection(ids))==72 and sum(i.endswith('_h140') for i in ids)-72==
                    362-72-number,'not a fixed budget')
            if 'Q' in group:
                planned=quota if number==36 else Counter(sorted(quota)[:18])
                require(Counter(stations[k]['stratum'] for k in low)==planned,group)
            require(chosen.setdefault(group,low)==low,group)
    original=chosen['T36']
    out={'b332','b334','b342'}
    direct={'b329','b335','b347'}
    angle={'b329','b334','b346'}
    require(original-out|direct==chosen['T36_directed'] and
            original-out|angle==chosen['T36_direction'],'direct swap changed')
    require(sorted(stations[k]['low']['base_xy_m'] for k in direct)==
            sorted(stations[k]['low']['base_xy_m'] for k in angle),'base positions')
    locked=read(S/'preaudit.json')
    for seed,names in [(13,['b304','b313','b290']),(37,['b224','b066','b249']),(73,['b178','b279','b288'])]:
        require(set(names)<=set(locked['random_pool']) and original-out|set(names)==chosen['T36_random_'+str(seed)],
                ('wrong seeded substitution',seed))
    return chosen


def contrast(base,method):
    a,b=base['summary'],method['summary']
    first={row['q']:row for row in base['rows']}
    second={row['q']:row for row in method['rows']}
    require(first.keys()==second.keys(),'different queries')
    seg=defaultdict(int)
    gained=[]
    lost=[]
    for q in sorted(first):
        x,y=first[q],second[q]
        require(x['segment']==y['segment'],'wrong segment')
        delta=int(y['C'])-int(x['C'])
        seg[x['segment']]+=delta
        if delta:
            (gained if delta>0 else lost).append(q)
    require(sum(seg.values())==b['C']-a['C'],'paired difference')
    return dict(delta=b['C']-a['C'],segments=dict(seg),gained=gained,lost=lost,
                new_severe=sorted(set(b['severe_ids'])-set(a['severe_ids'])),
                wrong_change=b['wrong']-a['wrong'],strict_change=b['strict']-a['strict'])


def decision(runs):
    dev=runs['dev_001']
    hold=runs['confirm_001']
    require(set(hold)==set(meta('confirmation')['series']) and len(hold)==24,'incomplete confirmation')
    require(len(dev)==26,'incomplete development')
    base=dev[BASE]['summary']
    nominated=meta('nomination')
    # Measured time is only the third tie-break. Check counts from matrices before sorting.
    eligible=[]
    for desc in ('AlexNet','NetVLAD'):
        for v in ('V00','V10','V01','V11'):
            key=f'{desc}_{v}_A_X'
            got=dev[key]['summary']
            sealed=nominated['candidates'][key]
            require(all(sealed[k]==x for k,x in got.items()),('nomination diverged',key))
            if got['C']>base['C'] and got['wrong']<=base['wrong'] and set(got['severe_ids'])<=set(base['severe_ids']):
                eligible.append((-got['C'],-got['strict'],sealed['mean_online_s'],key))
    order=[v[-1] for v in sorted(eligible)]
    require(order==nominated['priority'] and order[0]==nominated['extra']==EXTRA and
            meta('confirmation')['extra']==EXTRA and meta('confirmation')['primary']==PRIMARY,'nomination')
    records={}
    for method,repeat,icl in [(PRIMARY,'repeat11_001','regAlex11_001'),(EXTRA,'repeatNet11_001','regNet11_001')]:
        dev_delta=contrast(dev[BASE],dev[method])
        change=contrast(hold[BASE],hold[method])
        a=runs['repeat00_001'][BASE]['summary']['C']-dev[BASE]['summary']['C']
        b=runs[repeat][method]['summary']['C']-dev[method]['summary']['C']
        noise=max(abs(a),abs(b),abs(b-a))
        icl_delta=contrast(runs['regAlex00_001'][BASE],runs[icl][method])
        rules=dict(complete=hold[BASE]['summary']['N']==hold[method]['summary']['N']==40
                   and len(change['segments'])==4 and hold[BASE]['summary']['C']<40,
                   gain=change['delta']>=2,noise=change['delta']>noise,
                   segments=sum(x>0 for x in change['segments'].values())>=3,
                   strict=change['strict_change']>=0,wrong=change['wrong_change']<=0,
                   severe=not change['new_severe'],development=dev_delta['delta']>0)
        candidate=all(rules.values())
        limited=icl_delta['delta']<0 or icl_delta['wrong_change']>0 or bool(icl_delta['new_severe'])
        records[method]=dict(development=dev_delta,confirmation=change,envelope=noise,icl=icl_delta,
                             criteria=rules,candidate=candidate,scene_limited=limited)
    return records


def check_locks():
    development=meta('development')
    spec=meta('confirmation')
    require(digest(P/'protocol.md')==development['protocol'],'development protocol changed')
    require(all(spec[name]==digest(LOCK/(name+'.json')) for name in ('development','nomination')),
            'pre-confirmation record changed')
    require(fingerprint(meta('inputs'))==development['inputs'],'development parent inventory')
    for name,h in spec['release']['sources'].items():
        require(digest(REPO/name)==h,'confirmation source changed: '+name)
    release=meta('release')
    require(release['receipt']['lock_sha256']==digest(LOCK/'confirmation.json') and
            release['receipt']['poses_sha256']==spec['release']['poses_sha256'],'release lock')
    require(set(release['all_blind']['binding']['series'])==set(spec['series']),'holdout seal')
    require(set(spec['series'])=={f'{d}_{v}_{a}_{t}' for d in ('AlexNet','NetVLAD')
            for v in ('V00','V01','V10','V11','W') for a in (['A'] if v!='W' else ['A','W'])
            for t in ('SIFT','X')},'confirmation scope')
    require(spec['ids']==[f'new{i}_{j:02d}_h018' for i in range(4) for j in range(10)],'new IDs')


def load_run(name,index):
    rec=index[name]
    path=B/rec['path']
    require(digest(path)==rec['sha256'] and path.stat().st_size==rec['bytes'],path)
    b=read(path)
    require((b['scene'],b['split'],b['run'])==(rec['scene'],rec['split'],name),name)
    require(len(b['series'])==rec['series'] and len(b['orders'])==rec['orders'] and len(b['banks'])==rec['banks']
            and sum(len(p['pairs']) for p in b['banks'].values())==rec['pairs'],'bundle cardinalities')
    if name=='confirm_001':
        seal=meta('release')['all_blind']
        require({k:s['series'] for k,s in b['series'].items()}==seal['binding']['series'],'unsealed series')
        for s in b['series'].values():
            require(s['scoring_receipt']['start']>=seal['sealed']>=s['choice_receipt']['end'],
                    'truth before complete blind seal')
    return b


def recheck(index):
    from .audit_stations import verify as station_scores
    check_locks()
    required={'confirm_001','dev_001','localize_001','direct00_001','direct11_001',
              'repeat00_001','repeat11_001','repeatNet00_001','repeatNet11_001',
              'regAlex00_001','regAlex11_001','regNet00_001','regNet11_001'}
    require(set(index)==required|{'low18_001'},'missing experiment')
    selection=check_budget(True)
    trials=station_scores()
    byrun={}
    counts=[]
    for name in index:
        doc=load_run(name,index)
        results=check_bundle(doc)
        byrun[name]=results
        if name in ('localize_001','low18_001'):
            groups={k for k,v in selection.items() if len(v)==(36 if name=='localize_001' else 18)}
            require(set(results)=={g+'_'+key for g in groups for key in ('own','fixed')},'missing station trial')
        if name in ('dev_001','confirm_001'):
            for tool in ('SIFT','X'):
                n=sum(len(v['pairs']) for v in doc['banks'].values() if v['local']=='A' and v['tool']==tool)
                require(n==3840,'missing full candidates')
                counts.append(n)
    for name,results in byrun.items():
        if not name.startswith(('direct','repeat')):
            continue
        for tag,rec in results.items():
            prev=byrun['dev_001'][tag]
            for old,new in zip(prev['rows'],rec['rows'],strict=True):
                require(all(old[k]==new[k] for k in ('q','chosen','g','estimate_c2w','state','strict','severe')),
                        ('cold disagreement',name,tag,old['q']))
    decisions=decision(byrun)
    total=sum(len(x) for x in byrun.values())
    print('PASS',total,'conditions,',total*40,'query records,',sum(counts),'unique exhaustive pairs')
    print('PASS',len(selection),'rosters × 362 stations, 72 fixed scouts')
    print('PASS',trials,'quota scores, 36/18 task-off, high/low pixel denominators')
    for split in ('dev_001','confirm_001'):
        for desc in ('AlexNet','NetVLAD'):
            for v in ('V00','V11'):
                for t in ('X','SIFT'):
                    tag=desc+'_'+v+'_A_'+t
                    s=byrun[split][tag]['summary']
                    print(split,tag,'N/U/R/C','/'.join(str(s[k]) for k in 'NURC'),
                          'wrong/none/strict/severe','/'.join(str(s[k]) for k in ('wrong','no_pose','strict','severe')))
    for key,r in decisions.items():
        print(key,'delta',r['confirmation']['delta'],'noise',r['envelope'],'numeric gates',r['candidate'],
              'ICL delta',r['icl']['delta'],'new severe',r['icl']['new_severe'],
              'scene limited',r['scene_limited'],'failed gates',[k for k,v in r['criteria'].items() if not v])
    if all(byrun['confirm_001'][key]['summary']['C']==40 for key in decisions):
        print('Hall confirmation saturated for both candidates. Insufficient evidence for superiority.')
    return byrun,decisions


def lesson(index,q):
    split='confirm_001' if q.startswith('new') else 'dev_001'
    doc=load_run(split,index)
    result=check_bundle(doc)
    for tag in (BASE,PRIMARY,EXTRA):
        record=result[tag]
        f=next(r for r in record['rows'] if r['q']==q)
        s=record['summary']
        order=doc['orders'][doc['series'][tag]['order']]['data']['ranking'][q]
        print(tag,'top5',','.join(k.split('_')[0] for k in order[:5]))
        print(q,'first',f['first_correct_id'],f['first_correct'],'choice',f['g'],
              f['state'],'U/R/C','/'.join(str(s[k]) for k in 'URC'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--query',help='Show the measured result for one Hall ID')
    args=ap.parse_args()
    index=read(B/'index.json')['runs']
    if args.query:
        check_locks()
        lesson(index,args.query)
    else:
        recheck(index)


if __name__=='__main__':
    main()
