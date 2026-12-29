set -euo pipefail
set -x

python3 -B -m scripts.phase15.recheck
python3 -B -m scripts.phase15.recheck --lesson
python3 -B -m unittest -v scripts.phase15.test_portable
python3 -B - <<'PY'
from pathlib import Path
import csv

path = Path('study/phase15/evidence/tables/summary.csv')
with path.open(encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))

def check(run, tag, mode, expected):
    hits = [x for x in rows if x['run']==run and x['tag']==tag
            and x['mode']==mode and x['subset']=='all']
    assert len(hits)==1, (run,tag,len(hits))
    x = hits[0]
    result = tuple(int(x[k]) for k in ('correct','wrong','no_pose','strict','severe'))
    assert int(x['n']) == 40 and int(x['failed']) == 0
    assert result == expected, (run,tag,mode,result)
    print(run,tag,mode,result)

for tag,mode,expected in [
    ('W_X','native',(40,0,0,29,0)), ('W_SIFT','native',(40,0,0,40,0)),
    ('Wfix_X','world',(0,0,40,0,0)), ('Wfix_SIFT','world',(15,1,24,4,1)),
    ('M90_X','native',(0,0,40,0,0)), ('M90_SIFT','native',(12,0,28,6,0))]:
    check('formal_001',tag,mode,expected)
for tag,expected in [('M36_X',(40,0,0,37,0)), ('G36_X',(40,0,0,35,0)),
                     ('T36_X',(34,3,3,22,2))]:
    check('acquisition_001',tag,'native',expected)
PY

