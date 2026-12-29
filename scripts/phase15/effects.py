"""Paired effects and denominators from the published query and attempt records."""
from collections import Counter,defaultdict
import argparse
import csv
import gzip
from pathlib import Path
import statistics

from .tables import E,table


def read_rows(folder,name):
    with gzip.open(folder/(name+'.csv.gz'),'rt',encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)


def quantile(data,p):
    a=sorted(float(x) for x in data if x not in ('',None))
    if not a:
        return None
    i=(len(a)-1)*p
    j=int(i)
    return a[j]+(i-j)*(a[min(j+1,len(a)-1)]-a[j])


def count(rr,key):
    return sum(int(r[key]) for r in rr)


def summarize(qs,attempts):
    assert len(attempts)==5*len(qs)
    n=len(qs)
    state=Counter(r['state'] for r in qs)
    correct=state['CORRECT']
    solved=[r for r in qs if r['state'] in ('CORRECT','WRONG')]
    why=Counter(r['rank1_failure'] for r in qs)
    status=Counter(r['status'] for r in attempts)
    by_query=defaultdict(list)
    for a in attempts:
        by_query[a['id']].append(a)
    assert set(state)<={'CORRECT','WRONG','NO_POSE','FAILED'}
    assert set(status)<={'INSUFFICIENT_MATCHES','INSUFFICIENT_DEPTH_MATCHES','RANSAC_FAILED',
            'INSUFFICIENT_RANSAC_INLIERS','INSUFFICIENT_REFINED_INLIERS','SOLVED','OPENCV_SOLVER_ERROR','NONFINITE_POSE'}
    no_covis=sum(not any(int(a['co_visible']) for a in aa) for aa in by_query.values())
    def qloss(rows):
        if any(a['status']=='SOLVED' for a in rows):
            return 'SOLVED'
        if all(a['status']=='INSUFFICIENT_MATCHES' for a in rows):
            return 'RGB'
        if all(a['status'] in ('INSUFFICIENT_MATCHES','INSUFFICIENT_DEPTH_MATCHES') for a in rows):
            return 'Z'
        if any(a['status']=='INSUFFICIENT_REFINED_INLIERS' for a in rows):
            return 'LM'
        if any(a['status'] in ('OPENCV_SOLVER_ERROR','NONFINITE_POSE') for a in rows):
            return 'ERROR'
        return 'RANSAC'
    halt=Counter(qloss(aa) for aa in by_query.values())
    assert halt['SOLVED']==len(solved)
    result=dict(n=n,correct=correct,percent=100*correct/n,wrong=state['WRONG'],no_pose=state['NO_POSE'],
         failed=state['FAILED'],solved=len(solved),strict=count(qs,'strict'),severe=count(qs,'severe'),
         top1=count(qs,'top1'),top5=count(qs,'top5'),no_eligible=sum(not int(r['eligible']) for r in qs),
         missed5=sum(int(r['eligible'])>0 and not int(r['top5']) for r in qs),
         correct_without5=sum(r['state']=='CORRECT' and not int(r['top5']) for r in qs),
         lost_with5=sum(r['state']!='CORRECT' and int(r['top5']) for r in qs),no_covis_sample=no_covis,
         far=why['DISTANT'],turn=why['ORIENTATION'],far_turn=why['DISTANT_AND_TURN'],
         sufficient=count(qs,'enough'),q_stop_rgb=halt['RGB'],q_stop_z=halt['Z'],q_stop_ransac=halt['RANSAC'],
         q_stop_lm=halt['LM'],q_stop_error=halt['ERROR'],attempts=len(attempts),native=count(attempts,'native'),
         matches=count(attempts,'matches'),depth=count(attempts,'depth'),judged=count(attempts,'judged'),
         verified=count(attempts,'correct'),q_cells_mean=count(attempts,'q_cells')/len(attempts),
         g_cells_mean=count(attempts,'g_cells')/len(attempts),
         q_max_cells_mean=statistics.mean(max(int(a['q_cells']) for a in aa) for aa in by_query.values()),
         enough12=sum(int(a['depth'])>=12 for a in attempts),pass_ransac=sum(
             a['status'] in ('INSUFFICIENT_REFINED_INLIERS','SOLVED') for a in attempts),
         fail_rgb=status['INSUFFICIENT_MATCHES'],fail_depth=status['INSUFFICIENT_DEPTH_MATCHES'],
         ransac_none=status['RANSAC_FAILED'],ransac_few=status['INSUFFICIENT_RANSAC_INLIERS'],
         refined_few=status['INSUFFICIENT_REFINED_INLIERS'],solver_errors=status['NONFINITE_POSE']+status['OPENCV_SOLVER_ERROR'],
         candidate_solved=status['SOLVED'],candidate_correct=sum(a['state']=='CORRECT' for a in attempts),
         candidate_wrong=sum(a['state']=='WRONG' for a in attempts),
         correct_candidate_not_returned=sum(r['state']!='CORRECT' and any(a['state']=='CORRECT'
            for a in by_query[r['id']]) for r in qs),empty_matches=sum(int(a['matches'])==0 for a in attempts))
    assert result['solved']+result['no_pose']+result['failed']==n
    assert result['candidate_solved']+sum(result[x] for x in (
        'fail_rgb','fail_depth','ransac_none','ransac_few','refined_few','solver_errors'))==5*n
    for key in ('border','missing','edge','outside','occluded','conflict'):
        result[key]=count(attempts,key)
    result['precision']=result['verified']/result['judged'] if result['judged'] else None
    result['inlier_fraction_solved_pairs_p50']=quantile([r['inlier_fraction'] for r in attempts if r['status']=='SOLVED'],.5)
    for key in ('t','r'):
        for label,p in (('p50',.5),('p90',.9)):
            result[key+'_returned_'+label]=quantile([r[key] for r in solved],p)
    for key in ('seconds_match','seconds_solve','seconds_local'):
        a=[float(r[key]) for r in qs]
        result[key+'_mean']=statistics.mean(a)
        result[key+'_p95']=quantile(a,.95)
    result['wrong_ids']=' '.join(q['id'] for q in qs if q['state']=='WRONG')
    result['severe_ids']=' '.join(q['id'] for q in qs if int(q['severe']))
    return result


def paired(left,right):
    assert left.keys()==right.keys()
    ids=sorted(left)
    def change(test,reverse=False):
        return [q for q in ids if (bool(test(left[q])),bool(test(right[q])))==((False,True) if reverse else (True,False))]
    hit=lambda a:a['state']=='CORRECT'
    wrong=lambda a:a['state']=='WRONG'
    gains=change(hit)
    losses=change(hit,True)
    return dict(n=len(ids),delta=len(gains)-len(losses),pp=100*(len(gains)-len(losses))/len(ids),
           gained=' '.join(gains),lost=' '.join(losses),new_wrong=' '.join(change(wrong)),
           removed_wrong=' '.join(change(wrong,True)),new_severe=' '.join(change(lambda a:int(a['severe']))),
           delta_sufficient=count(left.values(),'enough')-count(right.values(),'enough'),
           gained_sufficient=' '.join(change(lambda a:int(a['enough']))),
           lost_sufficient=' '.join(change(lambda a:int(a['enough']),True)),
           delta_strict=count(left.values(),'strict')-count(right.values(),'strict'),
           gained_strict=' '.join(change(lambda a:int(a['strict']))),
           lost_strict=' '.join(change(lambda a:int(a['strict']),True)))


def contrasts(groups):
    for tag in E:
        if (tag,'world') in groups:
            for a,b in [('world','native'),('common_W','common_A'),('fill','native'),('fill_near','native'),
                        ('blind_only','native'),('near','native'),('grid','native')]:
                yield (tag,a),(tag,b)
    order=[('Wfix_X','M90_X'),('Wfix_SIFT','M90_SIFT'),('M90_X','M90_SIFT'),('Wfix_X','Wfix_SIFT'),
           ('W_X','W_SIFT'),('M36_X','M36_SIFT'),('H_X','H_SIFT'),('T36_X','G36_X'),('T36_X','M36_X'),
           ('G36_X','M36_X'),('T36fix_X','G36fix_X'),('T36fix_X','M36fix_X'),('T36_X','T36fix_X'),
           ('G36_X','G36fix_X'),('M36_X','M36fix_X')]+[('T36_X',f'R36_{k}_X') for k in (13,37,73)]
    for tool in ('SIFT','X'):
        for a,b in [('W','M90'),('M90','H'),('M36','H'),('M90','M36')]:
            order.append((a+'_'+tool,b+'_'+tool))
    for a,b in order:
        if (a,'native') in groups and (b,'native') in groups:
            yield (a,'native'),(b,'native')
            if a.startswith('Wfix') and b.startswith('M90') and (a,'world') in groups:
                for m in ('grid','world','common_A','common_W','fill','fill_near'):
                    yield (a,m),(b,m)
    for tool in ('SIFT','X'):
        if ('W_'+tool,'native') in groups and ('Wfix_'+tool,'world') in groups:
            yield ('W_'+tool,'native'),('Wfix_'+tool,'world')


def blocks(index):
    segments=sorted({r['segment'] for r in index.values()})
    assert len(segments)==4 and len(index)==40
    yield 'all',index
    for s in segments:
        yield s,{q:r for q,r in index.items() if r['segment']==s}
        yield 'drop_'+s,{q:r for q,r in index.items() if r['segment']!=s}


def contrast_row(key,left,right,index,baseline):
    for (block,li),(name,ri) in zip(blocks(index),blocks(baseline),strict=True):
        assert block==name
        yield dict(**key,left=left[0],left_mode=left[1],right=right[0],right_mode=right[1],subset=block,**paired(li,ri))


def analyze(folder):
    groups=defaultdict(lambda:defaultdict(dict))
    pairs=defaultdict(list)
    for r in read_rows(folder,'queries'):
        key=r['scene'],r['run'],r['split'],r['phase']
        group=r['tag'],r['mode']
        assert r['id'] not in groups[key][group]
        groups[key][group][r['id']]=r
    for r in read_rows(folder,'attempts'):
        key=r['scene'],r['run'],r['split'],r['phase']
        pairs[key,(r['tag'],r['mode'])].append(r)
    summaries,effects,interact=[],[],[]
    for key,arms in groups.items():
        scene,run,split,phase=key
        header=dict(scene=scene,run=run,split=split,phase=phase)
        for group,index in arms.items():
            for subset,qs in blocks(index):
                if subset.startswith('drop_'):
                    continue
                aa=[a for a in pairs[key,group] if a['id'] in qs]
                row=summarize(list(qs.values()),aa)
                summaries.append(dict(**header,tag=group[0],mode=group[1],subset=subset,**row))
        for a,b in contrasts(arms):
            effects.extend(contrast_row(header,a,b,arms[a],arms[b]))
        if all((t,'native') in arms for t in E):
            e1,e2,e3,e4=[arms[t,'native'] for t in E]
            terms={q:int(e4[q]['state']=='CORRECT')-int(e2[q]['state']=='CORRECT')-
                    int(e3[q]['state']=='CORRECT')+int(e1[q]['state']=='CORRECT') for q in e1}
            for name,part in blocks(e1):
                net=sum(terms[i] for i in part)
                interact.append(dict(**header,subset=name,n=len(part),delta=net,pp=100*net/len(part),
                    nonzero={q:terms[q] for q in part if terms[q]}))
    extras=[('icl','acquisition_001','dev','select','M36_X','replay_001','diagnose','M36_X'),
            ('icl','transfer_001','confirm','gaussian','Cfix_X','replay_001','diagnose','M90_X')]
    for tag in ['Wfix_X','M90_X']:
        extras.append(('room','repeat_001','confirm','repeat',tag,'formal_001','confirm',tag))
    for scene,run,split,phase,l,other,op,r in extras:
        if (scene,run,split,phase) not in groups:
            continue
        left,right=groups[scene,run,split,phase][l,'native'],groups[scene,other,split,op][r,'native']
        header=dict(scene=scene,run=run,split=split,phase=phase)
        effects.extend(contrast_row(header,(l,'native'),(other+'/'+r,'native'),left,right))
    table(folder/'summary.csv',summaries)
    table(folder/'effects.csv',effects)
    table(folder/'interactions.csv',interact)
    print('summary, paired effects, interactions',len(summaries),len(effects),len(interact))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    analyze(**vars(parser.parse_args()))
