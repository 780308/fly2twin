"""Run CPU-only regression checks in temporary storage, independent of production outputs."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import omega_round2 as pipeline


def plane_fixture(root):
    ids = list(range(9))
    size = 64
    K = np.array([[60.0, 0.0, 31.5], [0.0, 60.0, 31.5], [0.0, 0.0, 1.0]])
    mask = np.ones((size, size), dtype=bool)
    mask[:5] = False
    mask[:, :6] = False
    windows = pipeline.plan_windows(ids, first=6, new=3, overlap=3)
    training = []
    for i in ids:
        pose = np.eye(4)
        pose[0, 3] = i * 0.01
        path = root / "input" / f"{i}.npz"
        pipeline.save_npz(path, rgb=np.ones((size, size, 3), np.uint8) * 127, domain=mask)
        training.append(
            {
                "id": i,
                "c2w": pose.tolist(),
                "K_model": K.tolist(),
                "model_input": pipeline.identity(path),
            }
        )
    planpath = root / "input/train.json"
    pipeline.save_json(
        planpath,
        {
            "working_units_per_scene_unit": 16,
            "working_origin_scene_unit": [0.0, 0.0, 0.0],
            "windows": windows,
            "training": training,
        },
    )
    contract = {
        "train_plan": pipeline.identity(planpath)["sha256"],
        "checkpoint_sha256": "test-only",
    }
    pipeline.save_json(root / "weights.json", {"sha256": "test-only"})
    for w, gauge in zip(windows, [2.0, 5.0]):
        n = len(w["idx"])
        extrinsic = np.tile(np.eye(4)[:3], (n, 1, 1))
        extrinsic[:, 0, 3] = -(np.asarray(w["idx"]) - w["idx"][0]) * 0.16 / gauge
        depth = np.ones((n, size, size), np.float32) * (1.6 / gauge)
        depth[:, ~mask] = gauge * 8.0
        conf = np.tile(np.arange(size, dtype=np.float32)[:, None], (n, 1, size))
        conf[:, ~mask] = 2000.0
        dst = root / "run/predictions" / w["id"] / "prediction.npz"
        pipeline.save_npz(
            dst,
            depth=depth[..., None],
            depth_conf=conf,
            extrinsic=extrinsic,
            intrinsic=np.tile(K, (n, 1, 1)),
            frame_ids=np.asarray(w["idx"]),
        )
        pipeline.save_json(
            dst.with_name("record.json"),
            {"prediction": pipeline.identity(dst), "contract": contract},
        )
    with patch.multiple(pipeline, OUT=root, RUN=root / "run", SIZE=size):
        pipeline.geometry()
    results = pipeline.read_json(root / "run/geometry/scales.json")
    for w, truth in zip(windows, [2.0, 5.0]):
        np.testing.assert_allclose(
            results["windows"][w["id"]]["scale_scene_per_local"], truth / 16, rtol=1e-6
        )
    np.testing.assert_allclose(results["shared_edges"][0]["ratio"], 2.5, rtol=1e-6)
    assert len(results["prefix_solutions"]) == 2
    with np.load(root / "run/depth/owner_prior.npz") as prior:
        np.testing.assert_array_equal(prior["ids"], ids)
        assert np.all(~prior["good"][:, ~mask])
        np.testing.assert_allclose(prior["depth_scene"][prior["good"]], 0.1, rtol=1e-6)
    with np.load(root / "run/geometry/off/initial.npz") as xyz:
        np.testing.assert_allclose(xyz["points"][:, 2], 0.1, rtol=1e-6)
    return {
        "geometry_adapter": "PASS",
        "trajectory_gauges_recovered": 2,
        "shared_edges": 1,
        "prefix_solves": 2,
        "tested": "optical-z, w2c conversion, source mask, overlap, solve, scene-unit restoration, fusion, owner-prior export",
        "lifetime": "temporary analytic plane; no fixture files published as model outputs",
    }


def compare_control():
    # Run the actual pairing code against the historical control on both sides; capture output in memory.
    with (
        patch.object(pipeline, "RUN", pipeline.BASE),
        patch.object(pipeline, "save_json") as capture,
    ):
        pipeline.paired_evaluation()
    report = capture.call_args.args[1]
    maximum = max(abs(x) for row in report["views"] for x in row["omega_minus_pgsr"].values())
    if maximum > 1e-12:
        raise AssertionError(f"Control self-comparison should be zero: {maximum}")
    return {
        "views": len(report["views"]),
        "metrics": ["fixed SH3 PSNR", "SSIM", "alpha>0.5", "point coverage"],
        "maximum_control_self_difference": maximum,
        "result_files_written": 0,
        "source": "same frozen PGSR control in both slots",
    }


if __name__ == "__main__":
    # Include native numeric regressions without spawning any neural forward or reading locked test pixels.
    names = ["recon_core.tests.test_scale", "recon_core.tests.test_fusion"]
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    with redirect_stderr(StringIO()):
        result = unittest.TextTestRunner(stream=StringIO()).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Native geometry regressions failed")
    with TemporaryDirectory(prefix="fly2twin-omega-interface-") as folder:
        adapter = plane_fixture(Path(folder))
    report = {
        "native_cpu_unit_tests": result.testsRun,
        "geometry_adapter_test": adapter,
        "pairing_control": compare_control(),
        "omega_weights_or_actual_forward_used": False,
    }
    pipeline.save_json(pipeline.OUT / "interface_checks.json", report)
    print(report)
