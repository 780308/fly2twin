python3 -B -m scripts.phase16.recheck
python3 -B -m scripts.phase16.recheck --query new2_01_h018
python3 -B -m unittest -v scripts.phase16.test_portable
python3 -B - <<'PY'
from pathlib import Path
import csv, gzip
p = Path('study/phase16/evidence/tables')
with (p/'summary.csv').open(encoding='utf-8', newline='') as f:
    rows = [r for r in csv.DictReader(f) if r['subset']=='all']
assert len(rows) == 98
for run, tag, expectation in [
    ('dev_001',     'AlexNet_V11_A_X',    (38,2,0,'35',27,15)),
    ('confirm_001', 'AlexNet_V11_A_X',    (40,0,0,'40',40,36)),
    ('confirm_001', 'AlexNet_V11_A_SIFT', (40,0,0,'40',40,35)),
    ('confirm_001', 'NetVLAD_V11_A_X',    (40,0,0,'40',40,34)),
    ('regAlex11_001','AlexNet_V11_A_X',   (26,1,1,'NA',26,26)),
    ('regNet00_001', 'NetVLAD_V00_A_X',   (27,1,1,'NA',26,26)),
    ('regNet11_001', 'NetVLAD_V11_A_X',   (28,1,1,'NA',27,27))]:
    r, = [v for v in rows if (v['run'],v['tag'])==(run,tag)]
    y = tuple(r[k] for k in ('C','wrong','severe','U_strict','R_strict','strict'))
    assert y == tuple(map(str,expectation)), (run,tag,y)
    print(run,tag,*y)
with gzip.open(p/'queries.csv.gz','rt',encoding='utf-8',newline='') as f:
    qs = list(csv.DictReader(f))
miss = [r['q'] for r in qs if r['run']=='confirm_001'
        and r['tag']=='AlexNet_V11_A_X' and r['R_strict']=='1' and r['strict']=='0']
assert sorted(miss) == ['new0_01_h018','new2_01_h018','new2_02_h018','new3_06_h018']
print('strict alternatives:',sorted(miss))
PY
