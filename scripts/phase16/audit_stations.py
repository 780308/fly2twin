"""Verify constrained selection decisions and pixel denominators without opening images."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from statistics import mean

from .recheck import OLD, S, digest, read, table, require


def quota_trials(n, stations, excluded, raw_quota):
    """Replay the geometry guard, task tie-breakers and all fallback decisions."""
    require(n in (36, 18), n)
    suffix = f'_quota{n}.json'
    seal = read(S/('seal'+suffix))
    require(seal['historic_selector_input']==digest(OLD/'tables/selector_input.json') and
            seal['scout_files']==144 and seal['removed_hidden_observations_replay_identical'], 'scouts')
    for src, dest in [('acquisition_order','order'),('selected_sites','sites'),('budgets','budget'),
                      ('groups','groups'),('audit','audit')]:
        require(digest(S/(dest+suffix)) == seal['products'][src+'.json'], ('roster seal',dest))
    audit = read(S/('audit'+suffix))
    rosters = read(S/('sites'+suffix))
    quota = Counter(sorted(raw_quota)[:n])
    require(Counter(audit['quota'])==quota and audit['geometry_fraction_of_feasible_max']==.95,
            'unexpected geometry guard')
    total = 0
    for leg in (f'GQ{n}', f'TQ{n}', f'TQ{n}_task_off'):
        task = leg.startswith('T')
        file = S/f'scores_{leg}.csv.gz'
        log = S/f'steps_{leg}.json'
        require(sha256(gzip.decompress(file.read_bytes())).hexdigest() == seal['products'][file.stem]
                and digest(log) == seal['products'][log.name], ('score seal',leg))
        prior = set(excluded)
        remaining = quota.copy()
        scores = defaultdict(dict)
        for row in table(file):
            i, site = int(row['step']), row['site']
            require(site not in scores[i] and row['stratum']==stations[site]['stratum'],'duplicate score')
            scores[i][site] = row
            total += 1
        trace = read(log)
        require(len(trace)==n and sorted(scores)==list(range(1,n+1)), 'missing step')
        chain = []
        for i, event in enumerate(trace,1):
            rows = scores[i]
            allowed = {s for s in stations if s not in prior and remaining[stations[s]['stratum']]>0}
            require(set(rows)==allowed and len(rows)==event['feasible_count'] and event['step']==i
                    and event['remaining_quota_before']==dict(+remaining), ('eligible sites',leg,i))
            g = {s:float(row['geometry_gain']) for s,row in rows.items()}
            t = {s:float(row['task_gain']) for s,row in rows.items()}
            best = max(g.values())
            guard = {s for s in rows if g[s]>=.95*best}
            require(guard=={s for s in rows if rows[s]['in_geometry_guard']=='True'} and
                    len(guard)==event['guard_count'] and best==event['feasible_geometry_max'], '95% guard')
            fallback = ('disabled' if not task else 'geometry_nonpositive' if best<=0 else
                        'task_constant_in_guard' if len({t[s] for s in guard})==1 else '')
            winner = (min(rows, key=lambda s:(-g[s],s)) if fallback else
                      min(guard, key=lambda s:(-t[s],-g[s],s)))
            require(event['fallback']==fallback and event['site']==winner and
                    [s for s in rows if rows[s]['won']=='True']==[winner] and
                    g[winner]==event['chosen_geometry_gain'] and t[winner]==event['chosen_task_gain'],
                    ('wrong quota winner',leg,i))
            remaining[stations[winner]['stratum']]-=1
            chain.append(winner)
            prior.add(winner)
        require(not +remaining and chain==rosters[f'GQ{n}' if leg.endswith('off') else leg],
                'quota or task-off')
        if leg==f'TQ{n}':
            require(sum(bool(x['fallback']) for x in trace)==audit['task_fallback_rounds'],'fallback')
    return total


def pixels(suffix):
    """Re-aggregate per-frame pixel counts at both heights, for each segment and overall."""
    frames = defaultdict(dict)
    for x in table(S/f'quality_frames{suffix}.csv'):
        common = (x['run_type'],x['group'],x['height_cm'])
        row = {k:int(x[k]) for k in ('reference','paired','good','good05','missing','excess')}
        require(0<=row['good05']<=row['good']<=row['paired']<=row['reference']<=640*480
                and row['good']+row['excess']==row['paired']
                and row['paired']+row['missing']==row['reference'], 'pixel conservation')
        require(x['id'].startswith(x['segment']+'_') and
                x['id'].endswith('_h'+x['height_cm'].zfill(3)), 'wrong height or segment')
        for section in (x['segment'],'all'):
            dest = frames[common+(section,)]
            require(x['id'] not in dest, 'duplicated frame')
            dest[x['id']] = row
    totals = table(S/f'quality{suffix}.csv')
    for summary in totals:
        key = tuple(summary[k] for k in ('run_type','group','height_cm','segment'))
        rows = list(frames.pop(key).values())
        require(len(rows)==int(summary['frames'])==(40 if key[-1]=='all' else 10), key)
        for k in rows[0]:
            require(int(summary[k])==sum(x[k] for x in rows), ('pixel sum',key,k))
        for k,rate,macro in [('good','q20','frame_mean_q20'),('good05','q5','frame_mean_q5'),
                             ('missing','missing_rate','frame_mean_missing')]:
            require(abs(float(summary[rate])-int(summary[k])/int(summary['reference']))<1e-12
                    and abs(float(summary[macro])-mean(x[k]/x['reference'] for x in rows))<1e-12, key)
    require(not frames, 'unreported pixel counts')
    return {x['group'] for x in totals}


def verify():
    data = read(OLD/'tables/selector_input.json')
    sites = {x['site']:x for x in data['sites']}
    excluded = {x['id'].split('_')[0] for x in data['scouts']}
    strata = Counter(sites[s]['stratum'] for s in data['fixed_m36_sites'])
    require(len(strata)==36 and set(strata.values())=={1},'M36 shares')
    count = sum(quota_trials(n,sites,excluded,strata) for n in (36,18))
    groups = set().union(*(pixels(s) for s in ('','_quota36','_quota18')))
    require(groups==set(read(S/'source_index.json.gz')), 'missing quality group')
    return count
