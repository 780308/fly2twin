"""Post-scoring confirmation checks from per-frame paired evidence; duplicated runs never add observations."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import subprocess
from .commons import fingerprint, read,save,sha
from .source import E,R17,REPO


def bits(record, gate):
    return bool(record and record[gate])


def paired(outcomes, method, comparator, key):
    wins,losses=[],[]
    for q, row in outcomes.items():
        a,b=bits(row['methods'][method],key),bits(row['methods'][comparator],key)
        if a and not b:
            wins.append(q)
        if b and not a:
            losses.append(q)
    return sorted(wins),sorted(losses)


def audit_triggers(root,features,policy):
    tag=next(k for k in policy if k.endswith('_X'))
    trace={}
    for mode in ('fallback','compare'):
        d=root/('trigger_'+mode)
        rec=read(d/'result.json')
        target=[]
        for q in sorted(features[tag]):
            five=features[tag][q]['five']
            solved=sorted([r for r in five if r['status']=='SOLVED'],
                          key=lambda r:(-r['inliers'],r['median_px'],r['rank']))
            if mode=='fallback' and not solved:
                target.extend([[q,r['g']] for r in sorted(five,key=lambda r:r['rank'])])
            if mode=='compare' and solved:
                target.append([q,solved[0]['g']])
            assert rec['decisions'][q]['plan']==policy[tag][q]['plans']['C/'+mode]
        assert sorted(target)==sorted(rec['pairs']) and len({q for q,g in target})==rec['triggered']
        if target:
            native=d/'SIFT/match'
            actual=read(native/'index.json')
            assert sorted([p['q'], p['g']] for p in actual['pairs'])==sorted(target)
            assert actual['raw']==sha(native/'pixels/result')
            assert read(native/'pixels/audit.json')['exit']==0
            assert [(r['q'],r['g'],r['points_sha']) for r in actual['pairs']]==[
                (r['q'],r['g'],r['points_sha']) for r in read(d/'SIFT/pairs.json')]
        else:
            assert read(d/'SIFT/empty.json')['n']==0
        trace[mode]=dict(queries=rec['triggered'],pairs=len(target),solver_seconds=rec['local_s'])
    return trace


def run(name):
    lock=read(E/'locks/confirmation.json')
    prereg=read(E/'development.json')
    seal=read(R17/'sealed_001/seal.json')
    score=read(R17/'confirm_eval_001/seal.json')
    assert score['started_after']==seal['time'] and score['blind']==sha(R17/'sealed_001/seal.json')
    assert len(seal['jobs'])==8
    seal_time=datetime.fromisoformat(seal['time'])
    score_start=datetime.fromisoformat((R17/'operations/confirm_score_001/start').read_text().strip())
    assert seal_time<=score_start<=datetime.fromisoformat(score['finished'])
    stats={}
    receipts={}
    en=read(R17/'scene/inputs.json')
    expected_baseline=lock['baseline']
    for batch in ['room17','route17']:
        base=Path(en[batch]['query'])
        issued=read(base/'release_receipt.json')
        locked_at=datetime.fromisoformat(subprocess.check_output(['git','show','-s','--format=%cI',issued['confirmation_commit']],
                                                                 cwd=REPO,text=True).strip())
        issue=datetime.fromtimestamp((base/'release_receipt.json').stat().st_mtime,timezone.utc)
        assert datetime.fromisoformat(lock['utc'])<=locked_at<=issue
        assert issued['confirmation_lock_sha256']==sha(E/'locks/confirmation.json')==seal['lock']
        assert sha(Path(en[batch]['truth']))==issued['poses_sha256']==lock['scene_query_plans_sha256'][batch]
        assert issued['manifest_sha256']==sha(base/'manifest.json')
        doc=read(base/'manifest.json')
        inputs=lock['assets'][batch].copy()
        inputs.update({'/input/query/'+r['rgb']:r['sha256']['rgb'] for r in doc['frames']})
        assert len(doc['frames'])==len({r['id'] for r in doc['frames']})==40
        truthfile=R17/'confirm_eval_001'/(batch+'.json')
        assert sha(truthfile)==score['files'][batch+'.json']
        all_eval=read(truthfile)['results']
        for job, expectation in seal['jobs'].items():
            if not job.startswith(batch+'_'):
                continue
            root=R17/'deploy'/job
            launch=root.with_suffix('.launch.json')
            assert sha(launch)==expectation['launch']
            rec=read(launch)
            assert rec['exit']==0 and rec['status']=='complete'
            assert issue<=datetime.fromisoformat(rec['started'])<=datetime.fromisoformat(rec['ended'])<=seal_time
            assert inputs==rec['parents']['data'] and rec['parents']['code']==lock['code']['deployed']
            assert expectation['decision']==sha(root/'decisions.json')
            assert expectation['blind']==sha(root/'blind.json')
            assert not any('/truth/' in q or '/scored/' in q for q in rec['opened'])
            f=read(root/'visual/features.json')
            d=read(root/'decisions.json')
            actual=audit_triggers(root,f,d)
            receipts[job]=dict(exit=0,started=rec['started'],finished=rec['ended'],trigger=actual,
                               release_receipt=sha(base/'release_receipt.json'),launch=sha(launch))
            if job.endswith('_002'):
                for field in ('rank','signatures','inputs','scores'):
                    assert expectation[field]==seal['jobs'][job[:-1]+'1'][field]
            if job!=batch+'_AlexNet_V11_001':
                continue
            tag='AlexNet_V11_X'
            e=all_eval[tag]
            wins,losses=paired(e,'V-held','B0','strict')
            seg={s:sum(q.startswith('new'+str(s)+'_') for q in wins)-sum(q.startswith('new'+str(s)+'_') for q in losses)
                 for s in range(4)}
            choose={}
            for strategy in ('B0','rank','median','fraction','B-geo','InLoc','V-base','V-common','V-random','V-held'):
                choose[strategy]=dict(strict=sum(bits(r['methods'][strategy],'strict') for r in e.values()),
                                      correct=sum(bits(r['methods'][strategy],'correct') for r in e.values()),
                                      severe=sum(bits(r['methods'][strategy],'severe') for r in e.values()))
            admissible=sum(any(bits(c,'strict') for c in r['candidates']) for r in e.values())
            severe, correct, removed_severe, removed_correct, insuff=[],[],[],[],[]
            for q,r in e.items():
                baseline=r['methods']['B0']
                pred=d[tag][q]['plans']['B/V-held']
                sol=sum(c is not None for c in r['candidates'])
                if sol==1 and baseline:
                    if baseline['correct']:
                        correct.append(q)
                        if pred['rejected']: removed_correct.append(q)
                    if baseline['severe']:
                        severe.append(q)
                        if pred['rejected']: removed_severe.append(q)
                    if pred['reason']=='INSUFFICIENT_EVIDENCE': insuff.append(q)
                else:
                    assert not pred['rejected']
                orig=r['methods']['B0']; alt=r['methods']['V-held']
                assert (orig is None)==(alt is None) and (sol != 1 or orig==alt)
            assert len(wins)<=admissible-choose['B0']['strict']
            added_severe,_=paired(e,'V-held','B0','severe')
            a_pass=(len(wins)-len(losses)>=2 and sum(v>0 for v in seg.values())>=3 and
                    choose['V-held']['correct']>=choose['B0']['correct'] and not added_severe)
            events=(len(severe)>=3 and len({q.split('_')[0] for q in severe})>=2 and len(correct)>=5)
            b_pass=events and len(removed_severe)>=2 and len({q.split('_')[0] for q in removed_severe})>=2 and not removed_correct
            assert expected_baseline=='X_InLoc'
            dual={}
            for method in ('C/fallback','C/compare'):
                improvements={}
                for k in ('strict','correct','severe'):
                    gain,loss=paired(e,method,'InLoc',k)
                    improvements[k]=dict(gain=gain,loss=loss,net=len(gain)-len(loss))
                dual[method]=dict(vs_locked_X_InLoc=improvements,
                        pass_new_benefit=(improvements['strict']['net']>0 or improvements['correct']['net']>0) and
                                          not improvements['severe']['gain'])
            stats[batch]=dict(A=dict(strict_R=admissible,strict_B0=choose['B0']['strict'],rescued=wins,lost=losses,
                              segment_net=seg,new_severe=added_severe,pass_gate=a_pass,by_method=choose),
                              B=dict(correct_single=correct,severe_single=severe,removed_severe=removed_severe,
                                     harmed_correct=removed_correct,insufficient=insuff,event_minimum=events,pass_gate=b_pass),
                              C=dual)
    report=dict(lock_sha=seal['lock'],seal_time=seal['time'],finished=score['finished'],received=receipts,
                confirmed=stats)
    save(E/'review'/(name+'.json'),report)
    for k,v in stats.items():
        print(k, v['A']['segment_net'],v['A']['pass_gate'],len(v['B']['severe_single']),len(v['B']['correct_single']),
              {n:r['pass_new_benefit'] for n,r in v['C'].items()})


if __name__=='__main__':
    import sys
    run(sys.argv[1])
