"""Derive the report's tables solely from the pixel-free archive (Python standard library).

python3 -B -m scripts.phase16.tables             # compare to archived tables
python3 -B -m scripts.phase16.tables --write     # rebuild, without running inference
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import gzip
import io
import json
import math
from statistics import mean, median

from . import recheck as rc

HALL = ('dev_001', 'confirm_001')
DESCRIPTORS = ('AlexNet', 'NetVLAD')
TOOLS = ('X', 'SIFT')
VARIANTS = ('V00', 'V10', 'V01', 'V11')


def fraction(a, b):
    return a / b if a is not None and b else None


def pct(values, p):
    """Linear sample quantile using (n-1)*p, missing when no estimate was returned."""
    if not values:
        return None
    a = sorted(values)
    i = (len(a) - 1) * p
    left = math.floor(i)
    return a[left] + (i - left) * (a[math.ceil(i)] - a[left])


def subsets(rows):
    yield 'all', rows
    for seg in sorted({x['segment'] for x in rows}):
        yield seg, [x for x in rows if x['segment'] == seg]
        yield 'except_' + seg, [x for x in rows if x['segment'] != seg]


def describe(rows):
    c = rc.count(rows)
    n, u, r, correct = [c[k] for k in 'NURC']
    summary = {k: c[k] for k in ('N', 'U', 'R', 'C', 'wrong', 'no_pose', 'failed',
                                  'strict', 'severe', 'geometric1', 'geometric5')}
    summary.update(U_N=fraction(u, n), R_N=r/n, R_U=fraction(r, u), C_R=fraction(correct, r),
                   C_N=correct/n, N_minus_U=n-u if u is not None else None,
                   U_minus_R=u-r if u is not None else None, R_minus_C=r-correct,
                   U_strict=sum(x['U_strict'] for x in rows) if u is not None else None,
                   R_strict=sum(x['R_strict'] for x in rows),
                   geo5_without_R=sum(x['geometric5'] and not x['R'] for x in rows),
                   R_without_geo5=sum(x['R'] and not x['geometric5'] for x in rows),
                   same_first=sum(bool(x['first_geo_id']) and x['first_geo_id']==x['first_correct_id']
                                  for x in rows) if u is not None else None)
    for k in rc.KS:
        summary[f'R{k}'] = c['recall'].get(str(k))
    for field, full in [('first_geo', all(x['ranking_n'] == 96 for x in rows)),
                        ('first_correct', u is not None)]:
        ranks = [x[field] for x in rows if x[field] is not None] if full else []
        summary[field + '_absent'] = n - len(ranks) if full else None
        for key, p in [('min', 0), ('q25', .25), ('median', .5), ('q75', .75), ('max', 1)]:
            summary[field + '_' + key] = pct(ranks, p)
    solved = [x for x in rows if x['estimate_c2w'] is not None]
    rc.require(len(solved) == c['C'] + c['wrong'], 'error denominator')
    summary['estimates'] = len(solved)
    for field, unit in [('t', 'm'), ('r', 'deg')]:
        values = [x[field] for x in solved]
        for key, p in [('median', .5), ('p95', .95)]:
            summary[f'{field}_{unit}_{key}'] = pct(values, p)
    summary.update(wrong_ids=c['wrong_ids'], severe_ids=c['severe_ids'],
                   no_pose_ids=[x['q'] for x in rows if x['state'] == 'NO_POSE'])
    return summary


def info(doc, tag):
    item = doc['series'][tag]
    order = doc['orders'][item['order']]['data']
    return dict(scene=doc['scene'], split=doc['split'], run=doc['run'], tag=tag,
                descriptor=order['descriptor'], variant=order['variant'],
                rgb=item['asset'], z=item['asset'], matcher=item['tool'], exhaustive=item['full'])


def augment(doc, item, rows):
    order = doc['orders'][item['order']]['data']['ranking']
    bank = {(p['q'], p['g']): p for name in item['banks'] for p in doc['banks'][name]['pairs']}
    for x in rows:
        refs = order[x['q']]
        five = [bank[x['q'], g] for g in refs[:5]]
        x.update(ranking_n=len(refs), checked_n=len(refs) if item['full'] else 5,
                 top5=refs[:5], solved5=sum(p['status']=='SOLVED' for p in five),
                 inliers5=[p.get('inliers') for p in five], reason5=[p['status'] for p in five])
    return bank


def costs(doc, tag):
    item = doc['series'][tag]
    if not item['latencies']:
        return None
    key = item['order']
    order = doc['orders'][key]['data']
    timing = order['timing']
    deploy = doc.get('deploy')
    gallery = deploy['gallery'] if deploy else None
    units = [doc['banks'][k] for k in item['banks']]
    t = list(item['latencies'].values())
    rc.require(len(t) == 40, 'incomplete timings')
    fields = {'extract': ['extract_s'], 'rank': ['rank_s'], 'retrieve': ['extract_s', 'rank_s'],
              'match5': ['match_s'], 'pose5': ['pose_s'], 'local5': ['match_s', 'pose_s'],
              'total': list(t[0])}
    rec = dict(**info(doc, tag), queries=len(t), gallery_n=len(order['active']),
               mode='cold_direct' if deploy else 'from_full' if item['full'] else 'from_subset',
               launch_wall_s=(datetime.fromisoformat(deploy['end']) -
                              datetime.fromisoformat(deploy['start'])).total_seconds() if deploy else None,
               recompute_gallery_s=gallery['wall_seconds'] if deploy else None,
               gallery_png_bytes=gallery['rgb_bytes_by_variant'][order['variant']] if deploy else None,
               rank_load_s=timing['load_s'], gallery_extract_s=timing['gallery_s'],
               rank_worker_rss_MiB=doc['workers'][key+'/features']['peak_rss_kib']/1024,
               rank_gpu_MiB=timing['gpu_mib'],
               match_shards=len(units), match_load_mean_s=mean(x['model_load_s'] for x in units),
               match_peak_MiB=max(x['gpu_peak_mib'] for x in units),
               match_reserved_MiB=max(x['gpu_reserved_mib'] for x in units),
               match_worker_rss_MiB=max(doc['workers'][k.rsplit('/',1)[0]+'/match/pixels']['peak_rss_kib']
                                       for k in item['banks'])/1024,
               choice_stage_wall_s=item['choice_receipt']['seconds'])
    for field, parts in fields.items():
        ms = [sum(x[p] for p in parts)*1000 for x in t]
        rec[field+'_mean_ms'] = mean(ms)
        rec[field+'_p95_ms'] = pct(ms, .95)
    return rec


def paired(run_a, tag_a, run_b, tag_b, reference, treatment):
    seg_base = dict(subsets(reference))
    for name, rows in subsets(treatment):
        base = seg_base[name]
        n = len(rows)
        left = {x['q']: x for x in base}
        right = {x['q']: x for x in rows}
        rc.require(len(base) == n and left.keys() == right.keys(), 'unpaired queries')
        rec = dict(run_from=run_a, tag_from=tag_a, run_to=run_b, tag_to=tag_b, subset=name, N=n)
        for key in ('C', 'R', 'strict', 'wrong', 'severe', 'no_pose', 'geometric5'):
            def passed(row):
                if key in ('wrong', 'no_pose'):
                    return row['state'] == key.upper()
                return bool(row[key])
            gains = [q for q in sorted(left) if passed(right[q]) and not passed(left[q])]
            lost = [q for q in sorted(left) if passed(left[q]) and not passed(right[q])]
            delta = len(gains) - len(lost)
            rec[key+'_delta'] = delta
            rec[key+'_pp'] = 100*delta/n
            rec[key+'_added'] = gains
            rec[key+'_removed'] = lost
        rec['intersection_n'] = sum(len(set(a['top5']) & set(right[a['q']]['top5'])) for a in base)
        rec['slots_n'] = 5*n
        rec['same_position_n'] = sum(a == b for row in base
                                     for a, b in zip(row['top5'], right[row['q']]['top5']))
        yield rec


def contrasts(byrun):
    """Each record is treatment minus reference. Keep the paired scores, not just the net."""
    for run in HALL:
        for tool in TOOLS:
            for d in DESCRIPTORS:
                def name(v, asset='A'):
                    return f'{d}_{v}_{asset}_{tool}'
                for before, after in [('V00', 'V10'), ('V00', 'V01'), ('V01', 'V11'),
                                      ('V10', 'V11'), ('V00', 'V11'), ('V00', 'W'), ('W', 'V11')]:
                    yield run, name(before), run, name(after)
                yield run, name('W', 'W'), run, name('W')
            for v in (*VARIANTS, 'W'):
                yield run, f'AlexNet_{v}_A_{tool}', run, f'NetVLAD_{v}_A_{tool}'
            yield run, f'AlexNet_V00_A_{tool}', run, f'NetVLAD_V11_A_{tool}'
        for tag in byrun[run]:
            if tag.endswith('_SIFT'):
                yield run, tag, run, tag[:-4]+'X'
    for run in ('localize_001', 'low18_001'):
        if run not in byrun:
            continue
        for key in byrun[run]:
            if key.endswith('_own'):
                yield run, key[:-3]+'fixed', run, key
        for mode in ('_own', '_fixed'):
            anchors = ('T36', 'M36', 'G36') if run == 'localize_001' else ('MQ18',)
            names = [k[:-len(mode)] for k in byrun[run] if k.endswith(mode)]
            pairs = [(g, h) for g in anchors for h in names if g != h] + (
                [('GQ36','TQ36'), ('T36_directed','T36_direction')] +
                [(f'T36_random_{i}', 'T36_directed') for i in (13,37,73)]
                if run == 'localize_001' else [('GQ18','TQ18')])
            for source, dest in pairs:
                yield run, source+mode, run, dest+mode
            if run == 'low18_001':
                for g, h in [('M36','MQ18'), ('GQ36','GQ18'), ('TQ36','TQ18')]:
                    yield 'localize_001', g+mode, run, h+mode
    for tool in TOOLS:
        for left, right in [('Alex00','Alex11'), ('Net00','Net11'), ('Alex00','Net00'),
                            ('Alex00','Net11'), ('Alex11','Net11')]:
            def reg(alias):
                return 'reg'+alias+'_001', ('AlexNet' if alias.startswith('Alex') else 'NetVLAD') + \
                    '_V'+alias[-2:]+'_A_'+tool
            yield *reg(left), *reg(right)
    for name in byrun:
        if name.startswith(('repeat', 'direct')):
            for tag in byrun[name]:
                yield 'dev_001', tag, name, tag


def interaction(results):
    for run in HALL:
        for desc in DESCRIPTORS:
            for tool in TOOLS:
                sets = [dict(subsets(results[run][f'{desc}_{v}_A_{tool}']['rows'])) for v in VARIANTS]
                for part in sets[0]:
                    n = len(sets[0][part])
                    for metric in ('R', 'C', 'strict', 'severe'):
                        a,b,c,d = counts = [sum(x[metric] for x in z[part]) for z in sets]
                        effects = {'10-00':b-a, '01-00':c-a, '11-01':d-c, '11-10':d-b,
                                   '11-00':d-a, '11-10-01+00':d-b-c+a}
                        yield dict(run=run, descriptor=desc, matcher=tool, subset=part, metric=metric,
                                   N=n, **dict(zip(VARIANTS,counts)), **effects,
                                   **{k+'_pp':v*100/n for k,v in effects.items()})


def shortlist(doc, missing):
    keys = doc['orders']
    for key, entry in keys.items():
        rank = entry['data']
        desc = rank['descriptor']
        origin = keys['rank/'+desc+'/V00']['data']['ranking']
        white = keys['rank/'+desc+'/W']['data']['ranking']
        ranks = rank['ranking']
        ids = [g for r in ranks.values() for g in r[:5]]
        hits = Counter(ids)
        def intersect(other):
            return sum(len(set(seq[:5]) & set(other[q][:5])) for q, seq in ranks.items())
        vals = [missing[i] for i in ids]
        yield dict(run=doc['run'], descriptor=desc, variant=rank['variant'], slots=len(ids),
                   common_V00=intersect(origin), common_W=intersect(white),
                   unique=len(hits), max_count=max(hits.values()),
                   top_ids=sorted(k for k,v in hits.items() if v == max(hits.values())),
                   hhi=sum((v/len(ids))**2 for v in hits.values()),
                   original_A_missing_median=median(vals), original_A_missing_mean=mean(vals),
                   frequencies=dict(sorted(hits.items())))


def hall_cases(doc, bytag, bank):
    """Protocol ID rule. All candidate labels here are strictly post-seal."""
    qposes, gposes = rc.calibration(doc)
    a, b = [{x['q']:x for x in bytag[tag]['rows']} for tag in (rc.BASE, rc.PRIMARY)]
    ranks = [doc['orders'][doc['series'][tag]['order']]['data']['ranking']
             for tag in (rc.BASE, rc.PRIMARY)]
    events = {}
    for kind, from_c, to_c in [('recovery', False, True), ('persistent', False, False),
                               ('regression', True, False)]:
        ids = [q for q in sorted(a) if a[q]['C']==from_c and b[q]['C']==to_c]
        record = events[kind] = dict(count=len(ids), ids=ids)
        if not ids:
            continue
        q = ids[0]
        record.update(query=q, V00=a[q], V11=b[q])
        selected = set(a[q]['top5'] + b[q]['top5'])
        for x in (a[q], b[q]):
            selected.update([x['first_geo_id'], x['first_correct_id']])
        details = {}
        for g in sorted(selected - {None}):
            p = bank[q,g]
            state, strict, severe, metres, degrees = rc.grade(p.get('estimate_c2w'),qposes[q]['c2w'])
            dm, dr = rc.deviation(gposes[g]['c2w'], qposes[q]['c2w'])
            details[g] = dict(rank_V00=ranks[0][q].index(g)+1,rank_V11=ranks[1][q].index(g)+1,
                geo_m=dm, geo_deg=dr, geo=dm<=.5 and dr<=30, state=state, strict=strict,
                severe=severe, error_m=metres, error_deg=degrees, **{k:p.get(k) for k in
                ('matches','depth','status','ransac_inliers','inliers','median_px')})
        record['same_id'] = details
    return events


def pair_overlap(doc):
    """Post-hoc Hall diagnostic. No entries here are visible to ranking or selection."""
    q, g = rc.calibration(doc)
    near = {(i,j) for i in q for j in g if rc.grade(g[j]['c2w'],q[i]['c2w'])[0]=='CORRECT'}
    records = []
    solved = {}
    for method in TOOLS:
        pairs = {(p['q'],p['g']):p for unit in doc['banks'].values()
                 if unit['local']=='A' and unit['tool']==method for p in unit['pairs']}
        rc.require(len(pairs)==len(q)*len(g)==3840, 'wrong exhaustive grid')
        states = {ij:rc.grade(p.get('estimate_c2w'),q[ij[0]]['c2w'])[0] for ij,p in pairs.items()}
        good = solved[method] = {ij for ij,v in states.items() if v=='CORRECT'}
        counts = Counter(i for i,j in good)
        sizes = [counts[i] for i in q]
        records.append(dict(run=doc['run'], matcher=method, pairs=len(states), correct=len(good),
                    wrong=sum(s=='WRONG' for s in states.values()), rejected=sum(s=='NO_POSE' for s in states.values()),
                    geometric=len(near), eligible_correct=len(near & good), eligible_other=len(near - good),
                    noneligible_correct=len(good-near), per_query_min=min(sizes), per_query_median=median(sizes),
                    per_query_max=max(sizes)))
    for row in records:
        row['correct_both']=len(solved['SIFT'] & solved['X'])
    return records


def render_csv(items):
    buf = io.StringIO()
    def serialize(v):
        if v is None:
            return 'NA'
        if isinstance(v, (dict, list)):
            return json.dumps(v, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False)
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, float):
            return format(v, '.12g')
        return v
    writer = csv.DictWriter(buf, fieldnames=list(items[0]), lineterminator='\n')
    writer.writeheader()
    for item in items:
        rc.require(item.keys()==items[0].keys(), 'inconsistent columns')
        writer.writerow({k:serialize(v) for k,v in item.items()})
    return buf.getvalue().encode()


def save(name, content, write):
    dest = rc.TABLE/name
    if name.endswith('.json'):
        raw = (json.dumps(content, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n').encode()
    else:
        raw = render_csv(content)
    packed = name.endswith('.gz')
    if write:
        dest.write_bytes(gzip.compress(raw, mtime=0) if packed else raw)
    original = gzip.decompress(dest.read_bytes()) if packed else dest.read_bytes()
    rc.require(raw == original, ('report table differs', name))
    print('PASS', name, len(content), 'records')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    index = rc.read(rc.B/'index.json')['runs']
    byrun, decisions = rc.recheck(index)
    summary, detail, stats, price, overlap = [], [], [], [], []
    cases = {}
    g = rc.read(rc.E/'room/gallery.json')
    missing = {x['id']:1-x['counts']['original_valid']/(640*480) for x in g['frames']}
    for name, records in byrun.items():
        doc = rc.load_run(name, index)
        for tag, result in records.items():
            rows = result['rows']
            meta = info(doc, tag)
            bank = augment(doc, doc['series'][tag], rows)
            detail.extend({**meta, **x} for x in rows)
            for subset, group in subsets(rows):
                summary.append(dict(**meta, subset=subset, **describe(group)))
            cost = costs(doc, tag)
            if cost:
                price.append(cost)
            if name in HALL and tag == rc.BASE:
                # V11 may not have been visited yet. The bank is identical for both variants.
                augment(doc, doc['series'][rc.PRIMARY], records[rc.PRIMARY]['rows'])
                cases[name] = hall_cases(doc, records, bank)
        if name in HALL:
            stats.extend(shortlist(doc, missing))
            overlap.extend(pair_overlap(doc))
    diffs = []
    for a, x, b, y in contrasts(byrun):
        diffs.extend(paired(a, x, b, y, byrun[a][x]['rows'], byrun[b][y]['rows']))
    save('summary.csv', summary, args.write)
    save('queries.csv.gz', detail, args.write)
    save('paired.csv.gz', diffs, args.write)
    save('shortlist.csv', stats, args.write)
    save('factorial.csv', list(interaction(byrun)), args.write)
    save('pair_overlap.csv', overlap, args.write)
    save('cost.csv', price, args.write)
    save('cases.json', cases, args.write)
    save('gates.json', decisions, args.write)


if __name__=='__main__':
    main()
