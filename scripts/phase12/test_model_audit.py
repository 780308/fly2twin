"""Numerical misses remain visible. Damaged or relabelled evidence must stop delivery."""
from copy import deepcopy
import unittest

from .model_audit import LIMITS, verdict


class ModelAuditTest(unittest.TestCase):
    def setUp(self):
        values = {k: v[1] for k, v in LIMITS.items()}
        self.groups = {"legacy": values.copy(), "extra": values.copy()}
        self.report = {
            "status": "PASS", "equal_weight_joint": {**values, "weights": {"legacy": .5, "extra": .5}},
            "gates": {k: {"operator": op, "threshold": t, "value": t, "status": "PASS"}
                      for k, (op, t) in LIMITS.items()},
        }

    def test_limits_are_inclusive(self):
        self.assertEqual(verdict(self.report, self.groups)["numeric_status"], "PASS")

    def test_preserve_failure(self):
        self.groups["legacy"]["coverage"] = .988
        self.report["equal_weight_joint"]["coverage"] = .989
        self.report["gates"]["coverage"].update(status="FAILED", value=.989)
        self.report["status"] = "FAILED"
        result = verdict(self.report, self.groups)
        self.assertEqual(result["failed_metrics"], ["coverage"])
        self.assertEqual(result["numeric_status"], "FAILED")
        self.report["status"] = "PASS"
        with self.assertRaises(ValueError):
            verdict(self.report, self.groups)

    def test_invalid_reports_block(self):
        for key, value in [("value", .991), ("threshold", .988), ("operator", "<="), ("status", "FAILED")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                copy = deepcopy(self.report)
                copy["gates"]["coverage"][key] = value
                verdict(copy, self.groups)
        self.report["equal_weight_joint"]["weights"] = {"legacy": 1, "extra": 0}
        with self.assertRaises(ValueError):
            verdict(self.report, self.groups)
