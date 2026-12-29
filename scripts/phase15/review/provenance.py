from base import *
import re,subprocess
from datetime import datetime
repo=P('/home/dongxianghong/projects/fly2twin_phase15_20261229');locks=repo/'study/phase15/evidence/locks';frozen=read(locks/'confirmation.json');rel=root/'release_001'
def actual(path):
 output=set()
 for line in path.read_text(errors='replace').splitlines():
  m=re.search(r'= \d+<(/[^>]+)>$',line)
  if m and 'O_WRONLY' not in line and 'O_DIRECTORY' not in line:output.add(P(m[1]))
 return output
def under(paths,root):return {k.relative_to(root).as_posix() for k in paths if k.is_relative_to(root)}
charts={t:{r['id']:r for r in read(prep/'lists'/f'{t}.json')['frames']} for t in ('confirm','gallery_low','build')};groups=read(prep/'lists/groups.json')
scouts=read(prep/'lists/scouts.json')['scouts']
for op in ('construction','confirmation'):
 grant=read(rel/(op+'.json'));commit=grant['freeze_commit'];git=lambda k:subprocess.check_output(['git','-C',str(repo),'show',commit+':'+k])
 assert json.loads(git('study/phase15/evidence/locks/confirmation.json'))==frozen and frozen['allowed'][op]==grant['allowed']
 for role,digest in grant['allowed'].items():
  stage=read(rel/f'{role}.json');m=read(capture/role/'manifest.json');ra=P(stage['trace']);assert h(ra.read_bytes())==stage['trace_sha256'] and h((capture/role/'manifest.json').read_bytes())==stage['manifest_sha256']
  assert stage['exit']==0 and stage['status']=='complete' and datetime.fromisoformat(stage['started'])>datetime.fromisoformat(frozen['utc'])
  inputs=m['inputs'];assert h((rel/(op+'.json')).read_bytes())==inputs[str(rel/(op+'.json'))]; assert m['source_sha256']==frozen['source_glb_sha256']
  for po,d in inputs.items():assert h(P(po).read_bytes())==d
  files=under(actual(ra),prep);inputs_read={p for p in files if not p.startswith('capture_001/'+role+'.pending/')}
  assert inputs_read==set(stage['reads']) and not any(p.startswith('capture_001') for p in inputs_read)
  if op=='construction':
   inp=charts['build'];expect=groups[role];assert set(['/'.join(['pilot',k,x+'.png']) for k in ('depth','rgb') for x in scouts])<=inputs_read and len(expect)==len(set(expect))==362;assert h(git('study/phase15/room/groups_frozen.json'))==digest
  else:inp=charts[role];expect=list(inp);assert h((prep/'lists'/f'{role}.json').read_bytes())==digest
  assert [r['id'] for r in m['frames']]==expect
  count=0
  for r in m['frames']:
   g=inp[r['id']];assert all(r[k]==g[k] for k in ['c2w','K','width','height','height_m','yaw_deg']);assert np.array_equal(r['K'],K) and g['height_m']==np.array(g['c2w'])[2,3]
   for key,d in r['sha256'].items():assert h((capture/role/r[key]).read_bytes())==d;count+=1
  print('release',role,'actual prep inputs',len(inputs_read),'frames',len(expect),'image hashes',count,'start',stage['started'],flush=True)
for arm in ('H','M36','M90'):
 run=root/'build_001'; raw=capture/arm;spec=read(raw/'manifest.json')['frames'];expected={str(raw/'manifest.json')}|{str(raw/r[k]) for r in spec for k in ('rgb','depth')}
 for stage in ('build','validate','observe'):
  folder=next((run/'_attempts').glob('*/'+stage+'/'+arm+'/open.trace'));paths=actual(folder)
  if stage=='build': wanted=expected
  elif stage=='validate':
   selected=read(run/'build'/arm/'layout/layout.json')['selected']
   wanted={str(raw/'manifest.json')}|{str(raw/spec[r['frame']]['rgb']) for r in selected}
  else: wanted=set()
  assert {str(x) for x in paths if x.is_relative_to(raw)}==wanted
  inputs=under(paths,prep)
  assert not any(s.startswith(('capture_001/confirm','capture_001/gallery_low')) for s in inputs)
  print('trace',arm,stage,'prep opened',len(inputs),'group RGB/depth',sum(x.endswith('.png') for x in inputs))
 pack=run/'package'/arm/'scene';man=read(run/'observe'/arm/'gallery/manifest.json');assert man['requests_sha256']==h((prep/'lists/gallery_low.json').read_bytes()) and [r['id'] for r in man['frames']]==list(charts['gallery_low'])
 for k,v in man['model'].items():assert h((pack/k).read_bytes())==v
 for rec in man['frames']:
  for k,ext in [('rgb','png'),('z','npy')]:assert h((run/'observe'/arm/'gallery'/k/(rec['id']+'.'+ext)).read_bytes())==rec[k+'_sha256']
 audited=0
for stage in ('rank','match','solve','intervene'):
 for au in sorted((formal/stage).glob('*/*/audit.json')):
  info=read(au);paths=actual(au.parent/'opens');assert not under(paths,root) and not any(str(x).startswith('/home/') for x in paths);assert info['exit']==0;audited+=1
 print('cumulative worker traces',stage,audited)
for arm in ('Wfix_SIFT','M90_SIFT','Wfix_X','M90_X'):
 rows=read(formal/'scored/confirm'/arm/'native.json'); pairs=[]
 for row in rows:
  if row['state']=='CORRECT':
   a=row['attempts'][row['rank']-1];pairs.append((row['id'],a['g'],a['dist'],a['deg'],a['co_visible']/a['samples'],a['correct'],a['q_cells'],row['t'],row['r']))
 if pairs:
  numer=np.array([v[2:] for v in pairs]);print(arm,'selected true query-to-gallery (dist,deg,visible,correct,qcells,est t,est deg), quartile(min/med/max)',np.quantile(numer,[0,.5,1],axis=0).round(4).tolist(),'first',sorted(pairs)[0])
