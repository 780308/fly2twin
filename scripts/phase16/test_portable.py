"""All negative controls perturb only temporary copies of the published data."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from . import recheck as c
from .choose import choose


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=c.read(c.B/'dev_001.json.gz')
        cls.bank=next(k for k in cls.data['banks'] if k.startswith('full/X/'))
        cls.q,cls.g=c.calibration(cls.data)

    def copy(self,change,source=None):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'perturbation.json.gz'
            source=self.data if source is None else source
            data=json.loads(json.dumps(source))
            change(data)
            path.write_bytes(gzip.compress(json.dumps(data).encode(),compresslevel=1))
            return c.read(path)

    def test_absent_pair(self):
        b=self.copy(lambda t:t['banks'][self.bank]['pairs'].pop(1))
        with self.assertRaisesRegex(ValueError,'full grid'):
            c.check_bundle(b)

    def test_duplicate(self):
        def corrupt(t):
            rows=t['banks'][self.bank]['pairs']
            rows[3]=rows[4]
        with self.assertRaisesRegex(ValueError,'repeated candidate'):
            c.check_bundle(self.copy(corrupt))

    def test_bank_switch(self):
        def corrupt(t):
            row=t['banks'][self.bank]['pairs'][0]
            row['z_sha']=c.meta('confirmation')['local']['W']['z'][row['g']]
        with self.assertRaisesRegex(ValueError,'wrong parent'):
            c.check_bundle(self.copy(corrupt))

    def test_wrong_ranking(self):
        def corrupt(t):
            rank=t['orders']['rank/AlexNet/V00']['data']['ranking']
            alt=t['orders']['rank/AlexNet/V11']['data']['ranking']
            q=sorted(rank)[0]
            rank[q]=alt[q]
        with self.assertRaisesRegex(ValueError,'different top five|wrong winner|inconsistent|cosine'):
            c.check_bundle(self.copy(corrupt))

    def test_tampered_status(self):
        def corrupt(t):
            t['series'][c.BASE]['rows'][0]['C']=True
        with self.assertRaisesRegex(ValueError,'inconsistent derived field'):
            c.check_bundle(self.copy(corrupt))

    def test_unselected_refusal(self):
        def corrupt(t):
            row=next(p for p in t['banks'][self.bank]['pairs']
                     if (p['q'],p['g'])==('confirm0_00_h018','g001_h018'))
            self.assertEqual((row['matches'],row['depth'],row['ransac_inliers']),(101,99,6))
            row['status']='INSUFFICIENT_MATCHES'
        with self.assertRaisesRegex(ValueError,'inconsistent refusal'):
            c.check_bundle(self.copy(corrupt))

    def test_tail_order(self):
        def corrupt(t):
            data=t['orders']['rank/AlexNet/V00']['data']
            rank=data['ranking']['confirm0_00_h018']
            rank[-2:]=rank[-2:][::-1]
        with self.assertRaisesRegex(ValueError,'inconsistent cosine matrix'):
            c.check_bundle(self.copy(corrupt))

    def test_tail_score(self):
        def corrupt(t):
            scores=t['orders']['rank/AlexNet/V00']['data']['scores']['confirm0_00_h018']
            scores[-1]-=.00001  # Still sorted.
        with self.assertRaisesRegex(ValueError,'inconsistent cosine matrix'):
            c.check_bundle(self.copy(corrupt))

    def test_unchosen_support_drift(self):
        def corrupt(t):
            row=next(p for p in t['banks'][self.bank]['pairs']
                     if (p['q'],p['g'])==('confirm0_00_h018','g001_h018'))
            row['ransac_inliers']=7  # Same refusal, different raw observation.
        with self.assertRaisesRegex(ValueError,'inconsistent pairs.json'):
            c.check_bundle(self.copy(corrupt))

    def test_missing_winner(self):
        def corrupt(t):
            t['series'][c.PRIMARY]['winners'].popitem()
        with self.assertRaisesRegex(ValueError,'missing decision'):
            c.check_bundle(self.copy(corrupt))

    def test_top_five_only(self):
        doc=c.read(c.B/'direct11_001.json.gz')
        sample=c.check_bundle(doc)[c.PRIMARY]
        self.assertIsNone(sample['summary']['U'])
        with self.assertRaisesRegex(ValueError,'U unavailable'):
            c.exact_u(sample['rows'])
        def corrupt(t):
            t['series'][c.PRIMARY]['full']=True
        with self.assertRaisesRegex(ValueError,'full grid'):
            c.check_bundle(self.copy(corrupt,doc))

    def test_candidate_tie_and_abstention(self):
        no=(False,None,None)
        self.assertEqual(choose([no]*5),0)
        self.assertEqual(choose([no,(True,22,.7),no,(True,22,.7),(True,21,.1)]),2)
        self.assertEqual(choose([no,(True,22,.7),no,(True,22,.5),(True,21,.1)]),4)
        with self.assertRaises(ValueError):
            choose([no]*4)

    def test_cutoffs(self):
        def pose(x):
            return [[1,0,0,x],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
        self.assertEqual(c.grade(pose(.5),pose(0))[0],'CORRECT')
        self.assertEqual(c.grade(pose(.05),pose(0))[1],True)
        self.assertEqual(c.grade(pose(1),pose(0))[2],False)
        self.assertEqual(c.grade(pose(1.00000001),pose(0))[2],True)


if __name__=='__main__':
    unittest.main()
