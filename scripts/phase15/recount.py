"""Portable pose and ranking checks. The only dependency is Python's standard library."""
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import acos, degrees, dist, isclose, isfinite, sqrt
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
STUDY=REPO/'study/phase15'
HISTORY=REPO/'study/phase14'
LOCK=STUDY/'evidence/locks'
K=[[420,0,319.5],[0,420,239.5],[0,0,1]]
E=('Wfix_SIFT','M90_SIFT','Wfix_X','M90_X')
DEPTH=('native','world','common_A','common_W','fill','blind_only','near','fill_near','grid')
BUDGET=('M36','G36','T36','R36_13','R36_37','R36_73')


def require(ok,*identity):
    if not ok:
        raise ValueError('Evidence mismatch: '+' '.join(map(str,identity)))


def js(p):
    return json.loads(p.read_bytes())


def sha(p):
    if p.is_symlink() or not p.is_file():
        raise ValueError('Missing regular file '+str(p))
    return sha256(p.read_bytes()).hexdigest()


def rows(p):
    with (gzip.open(p,'rt',encoding='utf8',newline='') if p.suffix=='.gz' else p.open(encoding='utf8',newline='')) as f:
        yield from csv.DictReader(f)


def unique(iterable,columns):
    result={}
    for r in iterable:
        index=tuple(r[k] for k in columns.split())
        require(index not in result,'duplicate',index)
        result[index]=r
    return result


def error(a,b):
    t=dist([r[3] for r in a[:3]],[r[3] for r in b[:3]])
    cosine=(sum(x*y for u,v in zip(a[:3],b[:3]) for x,y in zip(u[:3],v[:3]))-1)/2
    return t,degrees(acos(min(1,max(-1,cosine))))


def transform(a):
    require(len(a)==4 and a[3]==[0,0,0,1] and all(len(row)==4 and all(map(isfinite,row)) for row in a),'c2w')
    x,y,z=[v[:3] for v in a[:3]]
    require(dist([x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]],z)<1e-6,'right-handed pose')
    for j in range(3):
        for k in range(3):
            require(abs(sum(a[j][c]*a[k][c] for c in range(3))-int(j==k))<1e-6,'pose scale')
    return a


def camera(path,n):
    plan=js(path)
    require(plan['K']==K and plan['pixel_centres']=='integer' and plan['convention']=='opencv_c2w',path)
    answer={}
    for r in plan['frames']:
        require(r['id'] not in answer and r['K']==K and r['width']==640 and r['height']==480 and
                r['height_m']==r['c2w'][2][3] and r['height_m'] in (.18,1.4),'camera',r['id'])
        transform(r['c2w'])
        answer[r['id']]=r
    require(len(answer)==n,path,n)
    return answer


def geodata(only=False):
    truth,gate={},{}
    keys=[('icl','dev'),('icl','confirm')]+([] if only else [('room','confirm')])
    for scene,split in keys:
        folder=(HISTORY if scene=='icl' else STUDY/'room')/'lists'
        q=camera(folder/(split+'_low.json'),40)
        g=camera(folder/'gallery_low.json',96)
        require(Counter(r['segment'] for r in q.values())=={split+str(j):10 for j in range(4)},scene,split)
        truth[scene,split]=q,g
        for k,u in q.items():
            profile={}
            for name,v in g.items():
                t,r=error(u['c2w'],v['c2w'])
                profile[name]=(t,r,t<=.5 and r<=30)
            gate[scene,split,k]=profile
    return truth,gate


def outcome(row,pose,truth):
    if pose is None:
        require(row['state']=='NO_POSE' and not row['t'] and not row['r'] and
                row['strict']==row['severe']=='0','no solution',row['id'])
        return 'NO_POSE'
    t,r=error(transform(pose),truth)
    result='CORRECT' if t<=.5 and r<=30 else 'WRONG'
    require(isclose(t,float(row['t']),abs_tol=1.e-8) and isclose(r,float(row['r']),abs_tol=3.e-6)
            and int(row['strict'])==int(t<=.05 and r<=5) and int(row['severe'])==int(t>1 or r>60)
            and row['state']==result,'pose threshold',row['id'],t,r)
    return result


def expected(only,transfer):
    cases={}
    diag=E+('H_SIFT','H_X','M36_SIFT','M36_X','W_SIFT','W_X')
    for split in ('dev','confirm'):
        cases['icl','replay_001',split]=diag
    cases['icl','acquisition_001','dev']=tuple(a+'_X' for a in BUDGET)+('M36fix_X','G36fix_X','T36fix_X')
    if not only:
        cases['room','formal_001','confirm']=diag+('M36fix_X',)
        cases['room','repeat_001','confirm']=E[2:]
    if transfer:
        cases['icl','transfer_001','confirm']=('Cfix_X',)
    return cases


def lineage(t,cases):
    dirs=unique(rows(t/'lineage.csv'),'scene run split tag')
    require(set(dirs)=={base+(tag,) for base,arms in cases.items() for tag in arms},'method list')
    for key,r in dirs.items():
        scene,run,split,tag=key
        arm,tool=tag.split('_')[0],tag.split('_')[-1]
        physical=tag.rsplit('_',1)[0].removesuffix('fix')
        require(r['rgb']==physical and r['tool']==tool and r['base_z']==('M90' if tag in E+('Cfix_X',) else physical),key)
        require(r['ordering']==('fixed' if tag in E+('Cfix_X',) or 'fix_' in tag else physical),key,'order')
        require(r['match_end']<=r['solve_start']<=r['solve_end']<=r['score_start'],key,'seal chronology')
        if tag in E:
            root=key[:3]
            for other in E:
                if root+(other,) not in dirs:
                    continue
                ref=dirs[root+(other,)]
                for col in ('query_rgb','bank_z','poses','fixed','query_world_z','gallery_world_z'):
                    require(ref[col]==r[col],key,col)
                require((ref['bank_rgb']==r['bank_rgb'])==(ref['rgb']==r['rgb']),key,'RGB contrast')
        if tag in ('W_X','W_SIFT'):
            require(r['bank_z']==r['gallery_world_z'] and r['bank_rgb']==dirs[key[:3]+('Wfix_'+tool,)]['bank_rgb'],key)
    return dirs


def attempt(row,pose):
    n,d=int(row['matches']),int(row['depth'])
    verified,judged=int(row['correct']),int(row['judged'])
    require(0<=d<=n<=int(row['native']) and 0<=verified<=judged<=n,'point counts',row['id'])
    require(sum(int(row[k]) for k in ('border','missing','edge','outside','occluded','conflict','judged'))==n,
            'unknown classifications',row['id'])
    require(all(0<=int(row[k])<=min(verified,16) for k in ('q_cells','g_cells')),'support grid')
    require((not judged and not row['precision']) or (judged>0 and isclose(verified/judged,float(row['precision']))),
            'precision denominator')
    status=row['status']
    enough=lambda qty:int(qty)>=12 and int(qty)*4>=d
    if n<12:
        require(status=='INSUFFICIENT_MATCHES','mutual matches')
    elif d<12:
        require(status=='INSUFFICIENT_DEPTH_MATCHES','depth gate')
    elif status=='INSUFFICIENT_RANSAC_INLIERS':
        require(not enough(row['ransac_inliers']),'inlier rejection')
    elif status=='INSUFFICIENT_REFINED_INLIERS':
        require(enough(row['ransac_inliers']) and not enough(row['inliers']),'LM rejection')
    elif status=='SOLVED':
        require(enough(row['ransac_inliers']) and enough(row['inliers']) and
                isclose(int(row['inliers'])/d,float(row['inlier_fraction'])) and 0<=float(row['median_px'])<=3,
                'accepted inliers',row['id'])
    else:
        require(status in ('RANSAC_FAILED','OPENCV_SOLVER_ERROR','NONFINITE_POSE'),status)
    require((status=='SOLVED')==bool(row['estimate_c2w']),'estimate availability')
    return outcome(row,json.loads(row['estimate_c2w']) if row['estimate_c2w'] else None,pose)


def interventions(stack):
    for mode,a in stack.items():
        base=stack['native']
        for col in ('match_sha','native','g','samples','co_visible'):
            require(a[col]==base[col],mode,col)
        if mode=='grid':
            require(int(a['matches'])<=min(128,int(base['matches'])),'grid cap')
        else:
            require(a['used_sha']==base['match_sha'] and a['matches']==base['matches'],mode,'coordinates')
    if len(stack)>1:
        n={k:int(v['depth']) for k,v in stack.items()}
        require(set(n)==set(DEPTH) and n['common_A']==n['common_W']<=min(n['world'],n['native'])
                and stack['common_A']['index_sha']==stack['common_W']['index_sha'],'common indices')
        require(n['blind_only']<=n['near']<=n['world'] and n['fill_near']==n['native']+n['blind_only']
                and max(n['fill_near'],n['world'])<=n['fill']<=n['native']+n['world'],'exclusive depth accounting')


def fixed_sets():
    fixed=defaultdict(lambda:defaultdict(list))
    for split,pairs in js(LOCK/'frozen_pairs.json').items():
        for q,k,g in pairs:
            require(len(fixed[split][q])==k-1,'rank order',q,k)
            fixed[split][q].append(g)
        require(len(fixed[split])==40 and len(pairs)==200,'fixed coverage')
    return fixed


def verify_rows(t,only=False,transfer=False):
    cases=expected(only,transfer)
    truth,gate=geodata(only)
    methods=lineage(t,cases)
    fixed=fixed_sets()
    ranks={}
    for r in rows(t/'ranks.csv.gz'):
        scene,run,split,asset,q=[r[k] for k in ('scene','run','split','asset','id')]
        key=scene,run,split,asset,q
        names=r['ranking'].split()
        empty=r['empty'].split()
        require(key not in ranks and len(names)>=5 and len(names)+len(empty)==96 and
                set(names+empty)==set(truth[scene,split][1]),'ranking',key)
        ranks[key]=names
        if asset=='M90':
            if scene=='icl':
                require(names[:5]==fixed[split][q],q,'historical top 5')
            elif run=='formal_001':
                fixed['room'][q]=names[:5]
    for base,tags in cases.items():
        arms={a.rsplit('_',1)[0] for a in tags if 'fix_' not in a}
        require({key[3] for key in ranks if key[:3]==base}==arms,'gallery count',base)
        for arm in arms:
            require(sum(k[:4]==base+(arm,) for k in ranks)==40,'rank list',base,arm)
    keys='scene run split tag mode id'
    queries=unique(rows(t/'queries.csv.gz'),keys)
    required={base+(tag,mode,q) for base,tags in cases.items() for tag in tags
              for mode in (DEPTH if tag in E else ('native',)) for q in truth[base[0],base[2]][0]}
    require(set(queries)==required,'query count',len(queries),len(required))
    candidates=defaultdict(list)
    for r in rows(t/'attempts.csv.gz'):
        key=tuple(r[col] for col in keys.split())
        candidates[key].append(r)
    require(set(candidates)==set(queries),'missing attempts')
    results=defaultdict(dict)
    for key,q in queries.items():
        scene,run,split,tag,mode,name=key
        pred=truth[scene,split][0][name]
        p=gate[scene,split,name]
        gold=pred['c2w']
        src=methods[key[:4]]
        require(all(src[k]==q[k] for k in ('phase','version','tool','ordering','rgb','base_z')),key,'lineage')
        sequence=fixed[split if scene=='icl' else 'room'][name] if src['ordering']=='fixed' else ranks[
            scene,run,split,src['ordering'],name][:5]
        attempts=candidates[key]
        require([int(a['rank']) for a in attempts]==list(range(1,6)) and
                [a['g'] for a in attempts]==sequence,'candidate slot',key)
        require(pred['segment']==q['segment'] and int(q['eligible'])==sum(v[2] for v in p.values()) and
                int(q['top1'])==p[sequence[0]][2] and int(q['top5'])==any(p[x][2] for x in sequence),'retrieval',key)
        top=p[sequence[0]]
        why='PASS' if top[2] else 'NO_ELIGIBLE' if not int(q['eligible']) else (
            'ORIENTATION' if top[0]<=.5 else 'DISTANT' if top[1]<=30 else 'DISTANT_AND_TURN')
        require(why==q['rank1_failure'],'ranking cause')
        for j,a in enumerate(attempts):
            distance,angle,ok=p[a['g']]
            require(isclose(distance,float(a['dist']),abs_tol=1e-8) and isclose(angle,float(a['deg']),abs_tol=3e-6)
                    and int(a['eligible'])==ok and a['segment']==q['segment'] and a['version']==q['version'],
                    'joint pose gate',key,j)
            attempt(a,gold)
            if mode=='native':
                interventions({m:candidates[key[:4]+(m,name)][j] for m in (DEPTH if tag in E else ['native'])})
        winner=min((a for a in attempts if a['status']=='SOLVED'),
                   key=lambda a:(-int(a['inliers']),float(a['median_px']),int(a['rank'])),default=None)
        estimate=json.loads(winner['estimate_c2w']) if winner else None
        require(q['selected']==(winner['g'] if winner else '') and int(q['rank'])==(int(winner['rank']) if winner else 0)
                and (json.loads(q['estimate']) if q['estimate'] else None)==estimate,'selection',key)
        enough=any(int(a['correct'])>=12 and int(a['q_cells'])>=4 for a in attempts)
        require(int(q['enough'])==enough and isclose(sum(float(a['seconds_match']) for a in attempts),
                float(q['seconds_match'])),'sufficient or cost',key)
        outcome_code=outcome(q,estimate,gold)
        results[key[:-1]][name]=dict(state=outcome_code,segment=pred['segment'],sufficient=enough,
            wrong=outcome_code=='WRONG',correct=outcome_code=='CORRECT',severe=bool(int(q['severe'])),
            strict=bool(int(q['strict'])),top1=top[2],top5=any(p[x][2] for x in sequence))
    verify_legacy(queries,candidates,ranks)
    verify_stats(t,results,candidates)
    return results,len(queries),5*len(queries)


def verify_legacy(queries,candidates,ranks):
    source=HISTORY/'evidence/tables'
    def old(name):
        for row in rows(source/(name+'.csv')):
            if row['run']=='main_001' and row['asset'] in ('A_H','A_M90') and row['split'] in ('confirm','dev'):
                arm=row['asset'][2:]
                k=('icl','replay_001',row['split'],arm+'_SIFT','native',row['id'])
                yield row,k
    for r,k in old('ranks'):
        require(r['ranking'].split()==ranks[k[:3]+(r['asset'][2:],r['id'])],k,'archived rank')
    calls=0
    for r,k in old('attempts'):
        a=candidates[k][int(r['rank'])-1]
        require((r['gallery'],r['matches'],r['status'])==(a['g'],a['matches'],a['status']),k,'archived pair')
        for col,now in [('depth','depth'),('ransac','ransac_inliers'),('inliers','inliers'),('median_px','median_px')]:
            if r[col]:
                require(float(r[col])==float(a[now]),k,col)
        calls+=1
    require(calls==800,'archived attempts')
    historical=0
    for r,k in old('pnp'):
        a=queries[k]
        require(r['selected']==a['selected'] and int(r['hit'])==(a['state']=='CORRECT')
                and (not r['estimated_c2w'] and not a['estimate'] or json.loads(r['estimated_c2w'])==json.loads(a['estimate'])),
                k,'archived pose')
        historical+=1
    require(historical==160,'archived queries')


def verify_stats(t,results,candidates):
    def subset(group,name):
        if name=='all':
            return group
        skip=name.startswith('drop_')
        target=name.removeprefix('drop_')
        chosen={q:x for q,x in group.items() if (x['segment']==target)!=skip}
        require(len(chosen)==(30 if skip else 10),name)
        return chosen
    stats=unique(rows(t/'summary.csv'),'scene run split tag mode subset')
    require(len(stats)==5*len(results),'segment table size')
    for key,s in stats.items():
        group=subset(results[key[:-1]],s['subset'])
        attempts=[a for q in group for a in candidates[key[:-1]+(q,)]]
        for col in ('correct','wrong','strict','severe','sufficient','top1','top5'):
            require(sum(x[col] for x in group.values())==int(s[col]),key,col)
        require(int(s['no_pose'])==sum(x['state']=='NO_POSE' for x in group.values())
                and int(s['solved'])==int(s['correct'])+int(s['wrong']) and int(s['failed'])==0
                and len(group)==int(s['n']) and len(attempts)==int(s['attempts'])
                and isclose(100*int(s['correct'])/len(group),float(s['percent'])),key,'denominator')
        for col,orig in [('matches','matches'),('judged','judged'),('verified','correct'),('depth','depth')]:
            require(int(s[col])==sum(int(a[orig]) for a in attempts),key,col)
    pairs=unique(rows(t/'effects.csv'),'scene run split left left_mode right right_mode subset')
    for key,p in pairs.items():
        scene,run,split,l,lm,r,rm,name=key
        other,r=r.split('/') if '/' in r else (run,r)
        left=subset(results[scene,run,split,l,lm],name)
        right=subset(results[scene,other,split,r,rm],name)
        require(set(left)==set(right) and len(left)==int(p['n']),key,'pair count')
        for metric,gained,lost in [('correct','gained','lost'),('wrong','new_wrong','removed_wrong'),
                                   ('sufficient','gained_sufficient','lost_sufficient'),('strict','gained_strict','lost_strict')]:
            pos=sorted(q for q in left if left[q][metric] and not right[q][metric])
            neg=sorted(q for q in left if not left[q][metric] and right[q][metric])
            require(pos==p[gained].split() and neg==p[lost].split(),key,gained,lost)
            if metric=='correct':
                require(int(p['delta'])==len(pos)-len(neg) and isclose(100*int(p['delta'])/len(left),float(p['pp'])),key,'delta')
        require(p['new_severe'].split()==sorted(q for q in left if left[q]['severe'] and not right[q]['severe']),key,'serious')
    for r in rows(t/'interactions.csv'):
        roots=r['scene'],r['run'],r['split']
        n=[sum(x['correct'] for x in subset(results[roots+(tag,'native')],r['subset']).values()) for tag in E]
        require(n[3]-n[1]-n[2]+n[0]==int(r['delta']),'interaction',r['subset'])
