"""Small CPU-only tests for the new RGB-D, scoring, wheel and study interfaces."""
import csv
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts.phase12.runtime import REPO, sha
from . import evaluation as ev
from .acquire import unpack
from .inputs import split_pair, evenly
from .pipeline import stages
from .wheels import shaft_motion

STUDY = REPO/"study/phase13"


class Inputs(TestCase):
    def test_two_timestamps_must_be_inside_segment(self):
        for a,b,role in ((24.49,24.49,"build"), (24.50,24.51,"buffer"), (25,25,"dev"),
                         (25.009,24.999,"buffer"), (34.99,35,"buffer"), (35,35,"buffer"),
                         (35.5,35.5,"build"), (84.499,84.5,"buffer"), (85,94.999,"confirm"),
                         (94.999,95.001,"buffer"), (95.501,99,"build")):
            for pair in ((a,b),(b,a)):
                self.assertEqual(split_pair(*pair,0,100),role)

    def test_sampling_without_repeating_frames(self):
        for n in (1,95,96,362,1919):
            seq = evenly(range(n),362)
            self.assertEqual(len(set(seq)),min(362,n))
            self.assertTrue(np.all(np.diff(seq)>0))
            self.assertEqual(seq[0],0)
            self.assertEqual(seq[-1],n-1)

    def test_single_folder_and_non_regular_input_rejected(self):
        with TemporaryDirectory() as d:
            dest = Path(d)/"raw"
            dest.mkdir()
            tgz = dest.parent/"source.tar.gz"
            for filename,typ in (("../out.png",tarfile.REGTYPE), ("/absolute.png",tarfile.REGTYPE),
                                 ("holder",tarfile.SYMTYPE),("holder",tarfile.LNKTYPE),
                                 ("depth/0.png",tarfile.REGTYPE)):
                with tarfile.open(tgz, "w:gz") as f:
                    info = tarfile.TarInfo(filename)
                    info.type = typ
                    info.size = 1 if info.isreg() else 0
                    if not info.isreg():
                        info.linkname="../elsewhere"
                    f.addfile(info, BytesIO(b"x"))
                if filename.startswith("depth/"):
                    self.assertEqual(unpack(tgz,dest),1)
                    self.assertEqual((dest/filename).read_bytes(),b"x")
                    with self.assertRaises(FileExistsError):
                        unpack(tgz,dest)
                else:
                    with self.assertRaises(ValueError):
                        unpack(tgz,dest)
            self.assertFalse((dest.parent/"out.png").exists())

    def test_no_model_dependencies_for_A(self):
        cfg = dict(native_python="native", cpu_python="cpu")
        for scene in ("fr1","fr3","icl"):
            plan = list(stages(Path("run"),Path("raw"),cfg,scene,"A","dev",{}))
            self.assertFalse(any(p.gpu for p in plan))
            self.assertEqual({p.name for p in plan},{"survey","navigation","layout","A","queries"}
                             | ({"dry","onboard"} if scene=="fr1" else set()))
            seen=set()
            for p in plan:
                self.assertTrue(set(p.parents) <= seen)
                seen.add(p.name)
            if scene=="icl":
                with self.assertRaises(ValueError):
                    list(stages(Path("run"),Path("raw"),cfg,scene,"ABC","confirm",{}))
                continue
            ext=list(stages(Path("run"),Path("raw"),cfg,scene,"ABC","confirm",{}))
            self.assertEqual(plan,ext[:len(plan)])
            self.assertEqual(sum(p.name=="train" for p in ext),1)
            self.assertEqual(any(p.name=="score_confirm" for p in ext),scene=="fr3")

    def test_optical_depth_at_corner_includes_near_offset(self):
        from .mesh import triangles, raycast, rays
        k=np.array([[3.,0,1.],[0,3.,1.],[0,0,1.]])
        directions=rays(3,3,k)
        for z in (.01,.75,10.5):
            plane=triangles([[-8,-8,z],[8,-8,z],[8,8,z],[-8,8,z]], [[0,1,2],[2,3,0]])
            _,hit,valid=raycast(plane,np.eye(4),directions)
            if z==.75:
                np.testing.assert_allclose(hit,z,atol=1e-6)
                self.assertTrue(valid.all())
                self.assertGreater(np.linalg.norm(directions[0,0])*z,hit[0,0])
            else:
                self.assertFalse(valid.any())
                self.assertFalse(hit.any())


def view(name,x=0.,angle=0.):
    t=np.deg2rad(angle)
    c,s=np.cos(t),np.sin(t)
    return dict(id=name,c2w=[[c,-s,0,x],[s,c,0,0],[0,0,1,0],[0,0,0,1]])


class Retrieval(TestCase):
    def test_require_both_thresholds_on_same_candidate(self):
        q=[view("one")]
        g=[view("far",.501),view("angle",0.,30.01),view("good",.5,29.999)]
        truth=ev.errors(q,g)
        np.testing.assert_array_equal(truth[2],[[False,False,True]])
        rows=ev.join(q,g,[[0,1,2]],[[.9,.8,.7]],{0,1,2},truth)
        self.assertEqual((rows[0]["top1"],rows[0]["top5"]),(False,True))
        common=ev.join(q,g,[[0,1,2]],[[.9,.8,.7]],{0,1},truth)[0]
        self.assertEqual((common["matchable"],common["available_match"],common["top5"]),(True,False,False))

    def test_missing_gallery_and_empty_denominator(self):
        q,g=[view("q")],[view("g")]
        row=ev.join(q,g,[[]],[[]],set(),ev.errors(q,g))[0]
        self.assertIsNone(row["best"])
        self.assertTrue(row["matchable"])
        self.assertEqual(ev.summarize([row])["no_result"],1)
        self.assertEqual(ev.summarize([row])["top1"],dict(hits=0,n=1,rate=0.))
        self.assertIsNone(ev.summarize([])["top1"]["rate"])
        self.assertIsNone(ev.summarize([row])["rotation_deg"]["p90"])

    def test_manifest_id_digest_and_required_references(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            request=p/"requests.json"
            request.write_text(json.dumps({"frames":[view("a"),view("b")]}))
            entry=dict(id="b",status="PASS",image=request.name,sha256=sha(request))
            doc=dict(requests_sha256=sha(request),frames=[entry])
            file=p/"render_manifest.json"
            file.write_text(json.dumps(doc))
            rows=ev.load_manifest(p,request)
            self.assertEqual([r["status"] for r in rows],["MISSING","PASS"])
            with self.assertRaises(ValueError):
                ev.load_manifest(p,request,required=True)
            for change in (dict(frames=[entry,entry]),dict(frames=[dict(entry,id="other")]),
                           dict(frames=[dict(entry,sha256="bad")]),dict(requests_sha256="bad")):
                file.write_text(json.dumps({**doc,**change}))
                with self.assertRaises(ValueError):
                    ev.load_manifest(p,request)

    def test_deterministic_tie_and_invalid_features(self):
        from .blind import rank
        x=np.array([[1.,0.]])
        order,score=rank(x,np.array([[0,1],[1,0],[1,0]]))
        np.testing.assert_array_equal(order,[[1,2,0]])
        np.testing.assert_array_equal(score,[[1,1,0]])
        with self.assertRaises(ValueError):
            rank(x,np.array([[np.nan,1.]]))

    def test_per_example_pairs(self):
        a=[dict(id="q0",top1=False),dict(id="q1",top1=True)]
        b=[dict(id="q0",top1=True),dict(id="q1",top1=False)]
        self.assertEqual(ev.differences(a,b),dict(n=2,gains=["q0"],losses=["q1"],net=0))
        with self.assertRaises(ValueError):
            ev.differences(a,b[::-1])


class WheelsAndDelivery(TestCase):
    def test_wrap_around_both_directions(self):
        p=2*np.pi
        m=shaft_motion([p-.1,-p+.1,p-.1],[2.,2.,-2.],[0,.1,.2])
        self.assertEqual(m["wraps"],2)
        self.assertAlmostEqual(m["signed_change_rad"],0.)
        self.assertAlmostEqual(m["accumulated_abs_rad"],.4)
        self.assertAlmostEqual(m["integrated_speed_abs_rad"],.4)

    def test_unreliable_telemetry_is_not_summed(self):
        for speed,times in (([0,1],[0,0]),([0,7],[0,1]),([0,float("nan")],[0,.1]),([0,4],[0,1])):
            with self.assertRaises(ValueError):
                shaft_motion([0.,0.],speed,times)

    def test_offline_record_integrity(self):
        page=STUDY/"replay"
        evidence=json.loads((page/"sources.json").read_text())
        self.assertEqual(evidence["video_sha256"],sha(STUDY/evidence["media"]))
        self.assertEqual(evidence["data_sha256"],sha(page/"data.js"))
        data=json.loads((page/"data.js").read_text().removeprefix("window.EXPERIMENT=").strip().removesuffix(";"))
        self.assertEqual(len(data["depths"]),12)
        self.assertEqual(len(evidence["sources"]),100)
        for name, fields in evidence["sources"].items():
            self.assertEqual(fields["webp"],sha(page/"views"/(name+".webp")))
        for key,queries in data["visuals"].items():
            with (STUDY/f"visual/{key}.csv").open() as f:
                raw=list(csv.DictReader(f))
            self.assertEqual(len(queries)*5,len(raw))
            for r in raw:
                for k,v in queries[r["id"]][r["arm"]].items():
                    self.assertEqual(v,r[k])
        self.assertEqual([int(r["tick"]) for r in data["clock"]],list(range(0,2408,4)))
        self.assertEqual(sum(map(len,data["paths"].values())),192)
        with (STUDY/"physical/admission_replay_paths.csv").open() as f:
            admission=list(csv.DictReader(f))
        self.assertEqual(len(admission),384)
        for t in admission:
            r,=[r for r in data["paths"][t["scene"]+"_"+t["split"]] if r["id"]==t["id"]]
            self.assertEqual(r["decision"],t["admission"])
