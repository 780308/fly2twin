"""Offline Phase XV evidence check. No ML library, model, GPU, network or server path."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import pairwise
import json
from math import dist,isclose
from pathlib import Path
import statistics
import sys

from .recount import (REPO,STUDY,HISTORY,LOCK,E,BUDGET,camera,geodata,js,require,rows,
                      sha,unique,verify_rows)

EVIDENCE=STUDY/'evidence'
TABLES=EVIDENCE/'tables'
SELECTION=EVIDENCE/'selection/icl'


def frozen():
    for f in ['development','confirmation']:
        doc=js(LOCK/(f+'.json'))
        for name,digest in doc['files' if f=='development' else 'sources'].items():
            require(sha(REPO/name)==digest,name,f)
    store=js(LOCK/'inventory.json')
    for name,digest in store['historical'].items():
        require(sha(HISTORY/name)==digest,name)
    payload=js(LOCK/'files.json')
    pack=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    require(len(payload)==store['n']==1504 and sha256(pack).hexdigest()==store['files_fingerprint'],'old inventory')
    room=js(LOCK/'confirmation.json')
    require(room['room_lock_sha256']==sha(STUDY/'room/lock.json') and
            room['groups_sha256']==sha(STUDY/'room/groups_frozen.json') and
            set(room['preexisting'])=={'pilot','calibration','source','lists'},'confirmation lock')
    for name,digest in room['files'].items():
        require(sha(STUDY/'room'/('' if name=='geometry.json' else 'lists')/name)==digest,name)
    require(set(room['allowed']['construction'])=={'H','M90','M36'} and
            set(room['allowed']['confirmation'])=={'confirm','gallery_low'},'confirmation arms')
    for label,digest in room['allowed']['confirmation'].items():
        require(room['files'][label+'.json']==digest,label)
    x=js(EVIDENCE/'calibration/geometry.json')
    require(x['positive']['precision']>.95 and x['permuted']['precision']<.02,'geometric controls')
    for col in ['X','SIFT']:
        probe=js(EVIDENCE/'calibration/translation.json')[col]
        require(probe['checks'][0]['p90']<3,'known translation',col)


def room_geometry():
    folder=STUDY/'room/lists'
    room=camera(folder/'build.json',724)
    q=camera(folder/'confirm_low.json',40)
    h=camera(folder/'confirm_high.json',40)
    scouts=js(folder/'scouts.json')['scouts']
    _,gate=geodata()
    geo=js(STUDY/'room/geometry.json')
    require(len(set(scouts))==len(scouts)==72 and len({r['site'] for r in room.values()})==362,'room inventory')
    require(not set(q)&set(room) and set(q)=={name.replace('h140','h018') for name in h},'holdout ids')
    def xy(r):
        return [r['c2w'][i][3] for i in [0,1]]
    distances=[]
    overlap=0
    for name,r in q.items():
        high=h[name.replace('h018','h140')]
        require(xy(r)==xy(high) and high['yaw_deg']==r['yaw_deg'],'height pairing')
        distances.append(min(dist(xy(r),xy(p)) for p in room.values()))
        gap=min(dist(r['base_xy_m'],p['base_xy_m']) for p in room.values())
        overlap+=gap<2*geo['footprint_radius_with_margin_m']
    n=sum(any(x[2] for x in gate['room','confirm',name].values()) for name in q)
    require(n>=32 and n==geo['joint_gallery_coverage_n'] and min(distances)>0 and
            statistics.median(distances)>=.2 and isclose(statistics.median(distances),geo['nearest_build_xy_m']['p50']),
            'room separation')
    for line in geo['routes']:
        sites=[r['base_xy_m'] for r in q.values() if r['segment']==line['segment']]
        require(len(sites)==10 and line['length_m']>=.5 and
                isclose(sum(dist(a,b) for a,b in pairwise(sites)),line['length_m']),'route length')
    require(len(geo['route_pairs'])==6 and min(r['centerline_gap_m'] for r in geo['route_pairs'])>
            2*geo['footprint_radius_with_margin_m'],'between-route footprints')
    return n,statistics.median(distances),overlap


def selection(t):
    meta=js(t/'selector_input.json')
    scouts={r['id'] for r in meta['scouts']}
    require(len(scouts)==72 and len(meta['sites'])==362 and all(x.endswith('_h140') for x in scouts),'scouts')
    sel=js(LOCK/'icl_selection.json')
    for f,digest in sel['products_sha256'].items():
        if f!='predictions.npz':
            require(sha(SELECTION/f)==digest,'decision artifact',f)
    require(sel['opened_scout_image_files']==144 and sel['absent']['same_products'] and
            sel['perturbed']['same_products'] and sel['perturbed']['mutated_files']>0,'selection replay')
    logs=defaultdict(dict)
    counts=Counter()
    for r in rows(t/'access.csv.gz'):
        counts[r['scene'],r['run'],r['asset'],r['stage']]+=1
        if r['run']=='select_001':
            logs[r['stage']][r['path']]=r['sha256']
    approved={'/input/build.json'}|{f'/pilots/{k}/{x}.png' for x in scouts for k in ('depth','rgb')}
    require(len(logs)==3 and all(len(v)==145 and set(v)==approved and v==logs['primary'] for v in logs.values()),
            'selection read set')
    for r in rows(t/'access_traces.csv'):
        require(counts[r['scene'],r['run'],r['asset'],r['stage']]==int(r['data_reads']) and r['exit']=='0','read trace')
    selected=js(SELECTION/'selected_sites.json')
    order=js(SELECTION/'acquisition_order.json')
    groups=js(SELECTION/'groups.json')
    require(set(groups)==set(BUDGET),'acquisition arms')
    for key,ids in groups.items():
        require(len(ids)==len({i.split('_')[0] for i in ids})==362 and set(order[key])==set(ids) and
                len(order[key])==362 and set(order[key][:72])==scouts and
                len(selected[key])==len(set(selected[key]))==36 and
                set(selected[key])=={i[:4] for i in ids if i.endswith('_h018')},'budget',key)
    for name in ('G36','T36','T36_feature_off'):
        steps=list(rows(SELECTION/('steps_'+name+'.csv')))
        require([r['site'] for r in steps]==selected['T36' if name=='T36' else 'G36'],'greedy order',name)
        for j,r in enumerate(steps):
            require(int(r['step'])==j+1 and int(r['candidates_remaining'])==290-j and
                    isclose(sum(float(r['cell_'+str(i)]) for i in range(16)),float(r['task_gain']),abs_tol=1e-8) and
                    all(0<=float(r['cell_'+str(i)])<=3 for i in range(16)),'feature sum',name,j)
    count=len(set(selected['T36'])-set(selected['G36']))
    require(count==js(LOCK/'expansion.json')['evidence']['selection_changed'],'selection change')
    return count


def inputs(t,only=False):
    values=defaultdict(list)
    for r in rows(t/'contributions.csv.gz'):
        values[r['scene'],r['run'],r['asset']].append(r)
    b=unique(rows(t/'builds.csv'),'scene run asset')
    require(set(b)==set(values) and len(b)==(9 if only else 13),'build ledger')
    rig=js(t/'protection.json')
    for key,record in b.items():
        scene,run,asset=key
        frames=values[key]
        require(len(frames)==362 and len({r['id'] for r in frames})==362 and
            int(record['input_frames'])==362 and sum(int(r['integrated'])>0 for r in frames)==int(record['effective_frames'])
            and sum(int(r['integrated']) for r in frames)==int(record['integrated_pixels'])
            and sum(int(r['valid']) for r in frames)==int(record['valid_pixels'])
            and sum(int(r['slot']!='') for r in frames)==int(record['slots'])==102
            and sum(r['slot']!='' and float(r['height_m'])==.18 for r in frames)==int(record['low_slots']),
            'input pixels or atlas',key)
        require([r['id'] for r in frames if int(r['integrated'])==0]==record['zero_ids'].split(),'unintegrated frames',key)
        if run!='main_001':
            target=js(SELECTION/'groups.json' if scene=='icl' else STUDY/'room/groups_frozen.json')[asset]
            require([r['id'] for r in frames]==target and len({x[:4] for x in target})==362,'one height per site',key)
            sorted_frames=sorted(frames,key=lambda r:int(r['order']))
            roster=js(STUDY/'room/lists/scouts.json')['scouts'] if scene=='room' else js(SELECTION/'acquisition_order.json')[asset][:72]
            require(set(roster)=={r['id'] for r in sorted_frames[:72]} and len(set(roster))==72 and
                all(name.endswith('h140') for name in roster) and sum(int(r['pilot']) for r in frames)==72 and
                sum(i.endswith('_h018') for i in target)=={'H':0,'M90':90}.get(asset,36),'pilot',key)
            require(sum(a['height_m']!=c['height_m'] for a,c in pairwise(sorted_frames))==int(record['height_switches']),
                    'height switches')
        if scene=='icl':
            require(int(record['physical_prims'])>0 and all(record[k]==rig[f] for k,f in [('physics','physics'),
                ('trajectory','trajectory'),('motion','motion_sha256'),('world','registration_sha256'),('rig','sha256')]),'rig',key)
        else:
            require(record['physical_prims']=='0' and not record['physics'],'visual only',key)
    if not only:
        first,again=[b['room',run,'M90'] for run in ('build_001','rebuild_001')]
        require(first['input_manifest']==again['input_manifest'],'repeat source')
        capture=unique(rows(t/'capture.csv'),'asset')
        for arm,(total,reused) in {'H':(362,72),'M36':(362,72),'M90':(362,72),'confirm':(80,0),'gallery_low':(96,0)}.items():
            r=capture[arm,]
            require((int(r['total']),int(r['reused']),int(r['new']))==(total,reused,total-reused),'sensor budget',arm)
        require(capture['pilot',]['sha256']==js(LOCK/'confirmation.json')['pilot_sha256'],'scout bytes')
    for w in rows(t/'workers.csv'):
        require(w['opened_task_files']==w['exit']=='0' and int(w['input_bytes'])>0,'blind worker',w['kind'])
        if w['kind']=='X':
            require(w['model']==js(LOCK/'development.json')['weights']['loftr_indoor'] and int(w['free_gpu_mib'])>=4100,
                    'model identity or GPU headroom')


def quality(t):
    frames=defaultdict(list)
    for r in rows(t/'frames.csv.gz'):
        k=tuple(r[c] for c in ('scene','run','split','asset','height_cm'))
        n=int(r['reference'])
        require(0<=int(r['good05'])<=int(r['good'])<=int(r['paired']) and int(r['missing'])+int(r['paired'])==n
                and int(r['good'])+int(r['excess'])==int(r['paired']),'depth partition',r['id'])
        frames[k].append(r)
    for r in rows(t/'quality.csv'):
        k=tuple(r[c] for c in ('scene','run','split','asset','height_cm'))
        sample=[x for x in frames[k] if r['segment']=='all' or x['segment']==r['segment']]
        require(int(r['n'])==len(sample)==len({x['id'] for x in sample})==(40 if r['segment']=='all' else 10),'quality n')
        for field,value in [('q05','good05'),('q20','good'),('missing','missing'),('psnr','psnr_db'),('lpips','lpips')]:
            data=[float(x[value])/(1 if value in ('lpips','psnr_db') else int(x['reference'])) for x in sample]
            require(isclose(statistics.mean(data),float(r[field]),abs_tol=1e-9),'quality',field,k)
    ranges=defaultdict(list)
    for r in rows(t/'range.csv'):
        ranges[tuple(r[c] for c in ('scene','run','split','asset','height_cm'))].append(r)
    require(set(frames)==set(ranges),'range coverage')
    for k,a in ranges.items():
        require(len(a)==3 and {x['band'] for x in a}=={'lt05','sensor','long'},k,'range bins')
        for m in ('reference','good05','good','missing','excess'):
            require(sum(int(x[m]) for x in a)==sum(int(x[m]) for x in frames[k]),k,m)


def decisions(data,only=False):
    def by(run,split,tag,field='correct',mode='native'):
        scene='room' if run in ('formal_001','repeat_001') else 'icl'
        return {q for q,v in data[scene,run,split,tag,mode].items() if v[field]}
    def dev(tag,field='correct'):
        return by('replay_001','dev',tag,field)
    def acquisition(tag,field='correct'):
        return by('acquisition_001','dev',tag+'_X',field)
    tool='X' if (len(dev('M90_X'))>len(dev('M90_SIFT')) and
        len(dev('M90_X','wrong'))<=len(dev('M90_SIFT','wrong'))) else 'SIFT'
    require(js(LOCK/'primary.json')['selected']==tool=='X','tool choice')
    gate=js(LOCK/'expansion.json')['evidence']
    for name in gate['arms']:
        for k in ['correct','wrong','sufficient','strict','severe']:
            require(len(acquisition(name,k))==gate['arms'][name][k],name,k)
    t,g=acquisition('T36'),acquisition('G36')
    first=len(t)>len(g) and len(acquisition('T36','wrong'))<=len(acquisition('G36','wrong'))
    recovered=dev('Wfix_X')-dev('M90_X')
    more=[]
    for i in range(4):
        def sufficient(arm):
            return sum(q.startswith('dev'+str(i)+'_') for q in acquisition(arm,'sufficient'))
        if sufficient('T36')>sufficient('G36'):
            more.append('dev'+str(i))
    require(len({q.split('_')[0] for q in recovered})<2 or len(more)<2,'inspect secondary gate')
    require(not first and gate['criterion1']==first and not gate['criterion2'] and not gate['expand'] and
            not js(LOCK/'confirmation.json')['expand'] and sorted(t-g)==gate['T_minus_G']['gains'] and
            sorted(g-t)==gate['T_minus_G']['losses'] and more==gate['T_minus_G']['more_sufficient'],'expansion')
    base=[len(by('replay_001','confirm',tag)) for tag in E]
    print('ICL old confirm E1/E2/E3/E4',*base,'/ 40')
    print('ICL dev M36 G36 T36 R13 R37 R73',*(len(acquisition(k)) for k in BUDGET),'/ 40')
    print('ICL T-G',len(t)-len(g),'wrong',len(acquisition('T36','wrong')),'W-only',len(recovered),
          'segments with more sufficient',len(more),'expand NO')
    if only:
        return
    first=[by('formal_001','confirm',tag) for tag in E]
    second=[by('repeat_001','confirm',tag) for tag in E[2:]]
    a,b=first[2:]
    x,y=second
    delta,delta2=len(a)-len(b),len(x)-len(y)
    noise=max(abs(len(a)-len(x)),abs(len(b)-len(y)),abs(delta-delta2))
    segments=[sum(q.startswith('confirm'+str(i)+'_') for q in a)-sum(
        q.startswith('confirm'+str(i)+'_') for q in b) for i in range(4)]
    print('King\'s Hall E1/E2/E3/E4',*map(len,first),'/ 40')
    print('E3-E4',delta,'segments',*segments,'repeat',len(x),len(y),'noise',noise,'/ 40')
    return dict(first=list(map(len,first)),repeat=list(map(len,second)),delta=delta,
                segment_delta=segments,noise=noise,appearance_direction=delta>noise and sum(v>0 for v in segments)>=3)


def lesson(t):
    traces=js(t/'traces.json')['cases']
    case=traces['segment2_recovery']
    q,g=case['query'],case['gallery']
    a=case['attempt']
    p=case['example']
    truth=camera(HISTORY/'lists/gallery_low.json',96)[g]['c2w']
    for source in ('A','W'):
        u,v=p['uvg']
        z=p[source+'_z']
        point=[(u-319.5)/420*z,(v-239.5)/420*z,z,1.]
        xyz=[sum(j*k for j,k in zip(line,point)) for line in truth[:3]]
        require(dist(xyz,p['xyz_'+source])<1.e-8,'optical z lift',source)
    require(p['correct'] and p['retained_as_inlier'] and sum(p['votes'][:6])==362,'support',q)
    require(q=='confirm2_00_h018' and g=='g019_h018','teaching case')
    trial=[r for r in rows(t/'attempts_native.csv') if r['tag']=='M90_X' and r['id']==q and r['scene']=='icl']
    require(len(trial)==5 and trial[0]['g']==g and all(int(trial[0][k])==a[k] for k in
          ('matches','depth','correct','judged','ransac_inliers','inliers','q_cells')),'case totals')
    print(q,g,'matches',a['matches'],'depth',a['depth'],'RANSAC',a['ransac_inliers'],'LM',a['inliers'])
    print('verified',a['correct'],'/',a['judged'],'cells',a['q_cells'],'/ 16')


def rebuilt(t):
    b=unique(rows(t/'builds.csv'),'scene run asset')
    a,c=[b['room',name,'M90'] for name in ('build_001','rebuild_001')]
    for field in ('input_manifest','mesh','atlas','layout'):
        require(a[field]==c[field],'same input repeat',field)
    traces=unique(rows(t/'lineage.csv'),'scene run split tag')
    for tool in E[2:]:
        x,y=[traces['room',run,'confirm',tool] for run in ('formal_001','repeat_001')]
        for col in ('fixed','bank_rgb','bank_z','query_rgb','filtered_pairs'):
            require(x[col]==y[col],'repeat bytes',col,tool)
    orders=unique(rows(t/'ranks.csv.gz'),'scene run split asset id')
    samples=list(rows(t/'room_rank_pairs.csv'))
    require(len(samples)==120,'room rank traces')
    for sample in samples:
        q,arm=sample['id'],sample['arm']
        first=orders['room','formal_001','confirm',arm,q]['ranking'].split()
        world=orders['room','formal_001','confirm','W',q]['ranking'].split()
        require(first[0]==sample['top'] and first.index(sample['first_eligible'])+1==int(sample['eligible_rank'])
                and world[0]==sample['w_top'] and world.index(sample['w_first_eligible'])+1==int(sample['w_eligible_rank']),
                'first eligible trace',q,arm)
        if arm=='M90':
            require(first==orders['room','repeat_001','confirm','M90',q]['ranking'].split(),'repeated ranking',q)
    sensors=js(EVIDENCE/'review/sensor_review.json')
    for name,expected in [('query',40),('gallery',96)]:
        require(len(sensors['per_frame_depth'][name])==expected,'sensor sample size',name)
    require(js(EVIDENCE/'review/edge_probe.json')['formal_arithmetic_differences']==0,'sensor rerender')


def run(short=False):
    from .inventory import portable
    portable(True)
    frozen()
    if short:
        lesson(TABLES)
        return
    n,spacing,overlap=room_geometry()
    changed=selection(TABLES)
    inputs(TABLES)
    quality(TABLES)
    rebuilt(TABLES)
    print('Room coverage %d/40, median build distance %.3f m, footprint overlap %d/40'%(n,spacing,overlap))
    print('Selection 72+254+36, changed',changed,'of 36')
    data,nq,na=verify_rows(TABLES)
    result=decisions(data)
    require(not result['appearance_direction'],'review Gaussian transfer decision')
    lesson(TABLES)
    print('PASS evidence |',nq,'query rows |',na,'attempts | 800 historical attempts')
    print('NOT_TRIGGERED expanded selection and Gaussian RGB transfer')
    print('Historical static false-pass gate FAIL retained | no navigation claim')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lesson',action='store_true')
    try:
        run(parser.parse_args().lesson)
    except (ValueError,KeyError,IndexError,OSError,TypeError,EOFError) as exc:
        sys.exit('FAIL '+str(exc))
