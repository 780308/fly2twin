"""Boundary and adversarial tests on tiny fixtures kept outside the research evidence."""
import unittest

import numpy as np

from .counts import acceptance, count_frame, paired, summary
from .guided import points_on_floor, project
from .quality import depth_counts, reference_masks
from .task_table import score_one


def record(site,seg,n,k):
    return count_frame(dict(segment=seg,site=site,id=site,height_cm=18,reference=n,
                            good05=k,good10=k,good=k,paired=k,missing=n-k,excess=0,
                            p90_m=0 if k else None,mae_m=0 if k else None))


class Endpoint(unittest.TestCase):
    def test_missing_and_far_are_disjoint(self):
        ref = np.array([.15,.25,1.,2.,0.])
        pred = np.array([.15,.40,0.,2.3,1.])
        result = depth_counts(ref,pred,pred>0,ref>0)
        self.assertEqual([result[k] for k in ("reference","missing","excess","good","good10")],[4,1,1,2,1])
        zero = depth_counts(ref,pred,pred>0,ref<0)
        self.assertEqual(zero["reference"],0)
        self.assertIsNone(zero["mae_m"])

    def test_inclusive_threshold(self):
        z = np.asarray([.4,.2,.1])
        pred = np.asarray([.2,.1,.05])
        result = depth_counts(z,pred,pred>0,z>0)
        self.assertEqual((result["good"],result["good10"],result["good05"]),(3,2,1))

    def test_non_nested_good_counts_rejected(self):
        row = record("a","s",10,5)
        for key,val in (("good05",6),("missing",4),("paired",3),("status","ERROR")):
            with self.assertRaises(ValueError):
                count_frame(dict(row,**{key:val}))

    def test_segment_then_view_equal_weights(self):
        base=[record("a","s",100,0),record("b","s",200,0),record("c","t",1,0)]
        arm=[record("a","s",100,75),record("b","s",200,50),record("c","t",1,0)]
        self.assertAlmostEqual(paired(base,arm)["effect"]["q20"],.25)
        self.assertAlmostEqual(summary(arm)["q20"],.25)
        self.assertAlmostEqual(summary(arm)["pixel_q20"],125/301)
        with self.assertRaises(ValueError):
            paired(base,[arm[0],arm[0],arm[2]])
        with self.assertRaises(ValueError):
            paired(base,[dict(arm[0],target_sha256="swapped"),*arm[1:]])

    def test_five_points_strictly_above_noise(self):
        result = dict(effect=.05,repeat_noise=.05,positive_segments=2,segments=dict.fromkeys(range(4)),
                      alternate_effect=0.,high_effect=-.05)
        checks = acceptance(result,result)
        self.assertTrue(checks["at_least_5pp"] and checks["high_loss_within_5pp"])
        self.assertFalse(checks["above_repeat"] or checks["majority"] or checks["other_selection"])

    def test_near_blind_zone_stays_in_reference(self):
        depth = np.zeros((480,640))
        depth[200,:6]=[.35,.5,1.,6.,7.,np.nan]
        bands=reference_masks(depth,np.eye(4),np.eye(3))
        self.assertEqual([int(bands[k].sum()) for k in ("all","lt05","mid","ge1","sensor","long")],
                         [5,1,1,3,3,1])

    def test_charged_scout_grid(self):
        pose = np.eye(4)
        k = np.array([[420,0,319.5],[0,420,239.5],[0,0,1.]])
        im = np.zeros((480,640),np.uint16)
        im[[0,0,479,479],[0,639,0,639]]=5000
        grid = points_on_floor([(pose,im)], k)
        self.assertEqual(set(grid[:,2]),{0,.1,.2})
        ids, z, uv = project(np.array([[0.,0.,.5],[0.,0.,3],[0.,0.,3.1],[0.,0.,-.5]]),pose,k,3)
        self.assertEqual(list(ids),[0,1])

    def test_same_candidate_joint_gate(self):
        make = lambda m: dict(c2w=m.tolist())
        query = dict(make(np.eye(4)),id="q",segment="s")
        far,flipped = np.eye(4),np.eye(4)
        far[2,3]=1.22
        flipped[0,0]=flipped[1,1]=-1
        gallery={"a":make(far),"b":make(flipped)}
        result = score_one(query,gallery,{"ranking":"a b","query_status":"PASS"},set(gallery),check=False)
        self.assertEqual([result[k] for k in ("available","eligible","five50")],[0,0,0])
        with self.assertRaises(ValueError):
            score_one(query,gallery,{"ranking":"a a","query_status":"PASS"},set(gallery),check=True)
