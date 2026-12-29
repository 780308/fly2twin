"""Exercise semantic checks with corrupt inputs, outside the content-digest check."""
import csv
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from .recheck import TABLES
from .recount import expected, lineage, rows, verify_rows


class Corrupt(unittest.TestCase):
    def setUp(self):
        scratch=TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder=Path(scratch.name)
        for f in ['ranks.csv.gz','queries.csv.gz','attempts.csv.gz','lineage.csv','effects.csv','interactions.csv','summary.csv']:
            shutil.copyfile(TABLES/f,self.folder/f)

    def change(self,name,edit):
        p=self.folder/name
        data=list(rows(p))
        edit(data)
        with (gzip.open(p,'wt',newline='') if name.endswith('.gz') else p.open('w',newline='')) as f:
            stream=csv.DictWriter(f,fieldnames=data[0].keys())
            stream.writeheader()
            stream.writerows(data)

    def test_missing_attempt(self):
        self.change('attempts.csv.gz',lambda data:data.pop(2))
        with self.assertRaisesRegex(ValueError,'candidate slot'):
            verify_rows(self.folder)

    def test_wrong_pose_despite_unchanged_score(self):
        def edit(data):
            r=next(r for r in data if r['state']=='CORRECT')
            pose=json.loads(r['estimate_c2w'])
            pose[0][3]+=3.
            r['estimate_c2w']=json.dumps(pose)
        self.change('attempts.csv.gz',edit)
        with self.assertRaisesRegex(ValueError,'pose threshold'):
            verify_rows(self.folder)

    def test_common_depth_mask(self):
        def edit(data):
            next(r for r in data if r['mode']=='common_W')['index_sha']='f'*64
        self.change('attempts.csv.gz',edit)
        with self.assertRaisesRegex(ValueError,'common indices'):
            verify_rows(self.folder)

    def test_wrong_rgb_control(self):
        def edit(data):
            data[1]['bank_rgb']=data[0]['bank_rgb']
        self.change('lineage.csv',edit)
        with self.assertRaisesRegex(ValueError,'RGB contrast'):
            lineage(self.folder,expected(False,False))

    def test_route_denominator(self):
        self.change('queries.csv.gz',lambda data:data.pop())
        with self.assertRaisesRegex(ValueError,'query count'):
            verify_rows(self.folder)


if __name__=='__main__':
    unittest.main()
