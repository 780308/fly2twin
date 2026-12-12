"""Pair full native images and crops against the frozen historical references."""
import csv
import json
import shutil
import sys
from pathlib import Path

from scripts.phase10.film.score_dev import compare, mean


def main(run, sources):
    study = Path('study/phase11')
    tails = json.loads((study/'protocol.json').read_text())['diagnostic']['native_worst4_by_baseline']
    out = study/'evidence/native'
    out.mkdir(exist_ok=True)
    rows = {}
    summaries = {}
    for source in sources:
        scores = run/source
        for arm, summary in json.loads((scores/'appearance.json').read_text())['arms'].items():
            if summaries.setdefault(arm, summary) != summary:
                raise ValueError(f'Inconsistent repeated scores for {arm}')
        with (scores/'per_view_roi.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['split'] == 'train':
                    continue
                for field in ['psnr_db','lpips_alex','rmse_8bit']:
                    row[field] = float(row[field])
                key = row['label'], row['region']
                arm_rows = rows.setdefault(row['arm'], {})
                if arm_rows.setdefault(key, row) != row:
                    raise ValueError(key)
        for filename in ['appearance.json','per_view_roi.csv','extra_056_comparison.webp','extra_029_comparison.webp','extra_070_comparison.webp','extra_078_comparison.webp']:
            output = out/f'{source}_{filename}'
            if filename.endswith('.csv'):
                output.write_text((scores/filename).read_text())
            else:
                shutil.copyfile(scores/filename, output)
    pairs = {}
    for arm, candidate in rows.items():
        for ref, baseline in rows.items():
            if ref == arm or (ref not in tails and not ref.startswith('R0-')):
                continue
            if baseline.keys() != candidate.keys():
                raise ValueError('Different view or crop list')
            full = [k for k in baseline if k[1]=='full']
            roi = [k for k in baseline if k[1] not in ('center','full')]
            if (len(full),len(roi)) != (20,8):
                raise ValueError('Incomplete evaluations')
            labels = tails.get(ref,tails['M-GS-old'])
            groups = {'full':full,'roi':roi,'fixed4':[(name,'full') for name in labels]}
            pair = {}
            for region, keys in groups.items():
                a = mean([baseline[k] for k in keys])
                b = mean([candidate[k] for k in keys])
                pair[region] = dict(base=a, candidate=b, **compare(a,b))
                if region != 'full':
                    del pair[region]['pass'], pair[region]['threshold']
            pair['deltas'] = []
            for k in full+roi:
                delta = compare(baseline[k],candidate[k])
                del delta['threshold'], delta['pass']
                pair['deltas'].append(dict(label=k[0],region=k[1],**delta))
            pairs[f'{arm} vs {ref}'] = pair
            if ref in tails and (arm.startswith('RGB') and ref=='M-RGB' or arm.startswith('H2') and ref=='M-GS-new' or arm.startswith('R0') and ref=='M-GS-old'):
                print(arm,[(round(pair[g]['candidate']['psnr_db'],4),round(pair[g]['candidate']['lpips_alex'],6),round(100*pair[g]['lpips_relative_improvement'],3)) for g in groups], sum(d['lpips_change'] < 0 for d in pair['deltas'][:20]),max(pair['deltas'][20:],key=lambda d:d['lpips_change']))
    (out/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2:])
