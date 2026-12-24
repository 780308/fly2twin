"""Adversarial checks of the public CPU audit. Only write to fresh temporary directories."""
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from . import check_copy, recheck, replicate
from .task_table import changes, error, read, rows, score_one, validate_attempts, write


def pose(x):
    return [[1.,0.,0.,x],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]


class ColdComparison(unittest.TestCase):
    def test_repeat_noise_accounts_for_common_mode_shift(self):
        result = replicate.paired_repetition([(3,7),(5,9)])
        self.assertEqual(result["effects"],[4,4])
        self.assertEqual(result["repeat_noise"],2)

    def test_repeat_noise_accounts_for_opposing_arm_shifts(self):
        result = replicate.paired_repetition([(3,7),(5,6)])
        self.assertEqual(result["effects"],[4,1])
        self.assertEqual(result["repeat_noise"],3)


class Localization(unittest.TestCase):
    def test_first_jointly_eligible_candidate_in_five(self):
        query = dict(id="q",segment="s",c2w=pose(0.))
        gallery = {name:dict(c2w=pose(.5 if name=="f" else 1.5)) for name in "abcdef"}

        def score(order):
            return score_one(query,gallery,dict(ranking=order,query_status="PASS"),set(gallery),check=False)

        missed = score("a b c d e f")
        found = score("a b c d f e")
        delta = changes([missed],[found])
        self.assertEqual(delta["hits50"]["net"],0)
        self.assertEqual(delta["five50"]["winning_gallery"],{"f":1})
        self.assertEqual(delta["five50"]["net"],1)
        self.assertEqual(score("f a b c d e")["hits45"],0)

    def test_nonfinite_pose(self):
        with self.assertRaisesRegex(ValueError,"pose matrix"):
            error(pose(0.),pose(float("nan")))

    def test_inliers_order_and_tie_break(self):
        order = dict(ranking="first second")
        solve = dict(status="SOLVED",selected="second",max_matches=64)
        a = dict(matches=64,depth=60,median_px=1.,rank=1,gallery="first",status="SOLVED",
                 ransac=16,inliers=15)
        b = dict(a,rank=2,gallery="second",median_px=.2)
        validate_attempts(solve,order,[a,b])
        for failed in ([b,a],[a,dict(b,median_px=1.)],[a,dict(b,inliers=14)],[a,dict(b,ransac=11)],[a]):
            with self.subTest(attempts=failed), self.assertRaises(ValueError):
                validate_attempts(solve,order,failed)


class Evidence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)/"tables"

    def copy(self):
        copytree(recheck.EVIDENCE/"tables",self.folder)
        self.inventory = self.folder/"inventory.json"
        return read(self.inventory)

    def test_omitted_digest(self):
        listing = self.copy()
        listing["tables"].pop("frames.csv")
        self.inventory.write_text(json.dumps(listing))
        with self.assertRaisesRegex(ValueError,"Incomplete table inventory"):
            recheck.verify_inventory(self.folder)

    def test_untracked_edit(self):
        self.copy()
        with (self.folder/"frames.csv").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError,"frames.csv"):
            recheck.verify_inventory(self.folder)

    def test_inconsistent_initialization(self):
        self.copy()
        source = self.folder/"gaussians.csv"
        data = rows(source)
        data[1]["seed"] = data[0]["seed"]
        source.unlink()
        write(source,data)
        with self.assertRaisesRegex(ValueError,"gaussians"):
            replicate.same_sources(recheck.EVIDENCE/"tables",self.folder)

    def test_mixed_run_even_if_rehashed(self):
        listing = self.copy()
        source = self.folder/"inputs.csv"
        source.write_text(source.read_text().replace(Path(listing["root"]).name,"other",1))
        listing["tables"][source.name] = recheck.hashfile(source)
        self.inventory.write_text(json.dumps(listing))
        with self.assertRaisesRegex(ValueError,"Incorrect run"):
            recheck.verify_inventory(self.folder)

    def test_no_change_in_declared_costs(self):
        listing = self.copy()
        source = self.folder/"costs.csv"
        items = rows(source)
        items[-1]["attempt"] = "other"
        source.unlink()
        write(source,items)
        listing["tables"][source.name] = recheck.hashfile(source)
        self.inventory.write_text(json.dumps(listing))
        with self.assertRaisesRegex(ValueError,"worker provenance"):
            recheck.verify_inventory(self.folder)

    def test_motion_request_from_wrong_tick(self):
        self.copy()
        file = self.folder/"motion.csv"
        records = rows(file)
        records[-1]["id"] = records[-2]["id"]
        file.unlink()
        write(file,records)
        with self.assertRaisesRegex(ValueError,"route"):
            recheck.verify_inputs(self.folder,"complete")

    def test_physical_unsupported_as_pass(self):
        copytree(recheck.EVIDENCE/"physical",self.folder)
        file = self.folder/"confirm_paths.csv"
        summary = self.folder/"confirm_summary.json"
        items = rows(file)
        self.assertEqual(items[0]["H_combined_body"],"UNKNOWN")
        items[0]["H_combined_body"] = "PASS"
        file.unlink()
        write(file,items)
        meta = read(summary)
        meta["table_sha256"] = recheck.hashfile(file)
        summary.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"conjunction"):
            recheck.physical_check(self.folder)

    def test_no_symlink_to_original_payload(self):
        root = self.folder
        root.mkdir()
        outside = root.parent/"outside"
        outside.write_bytes(b"abc")
        (root/"model").symlink_to(outside)
        index = root.parent/"index"
        index.mkdir()
        files = index/"files.txt"
        manifest = index/"SHA256SUMS"
        files.write_text("model\n")
        manifest.write_text(check_copy.digest(outside)+"  model\n")
        report = dict(status="PASS",file_list_sha256=check_copy.digest(files),
                      manifest_sha256=check_copy.digest(manifest),files=1,bytes=3)
        (index/"report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError,"payload entry"):
            check_copy.verify(root,index)


if __name__ == "__main__":
    unittest.main()
