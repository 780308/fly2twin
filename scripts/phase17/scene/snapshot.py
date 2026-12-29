"""Export compact source, geometry and construction evidence without query pixels."""
from statistics import median

from scripts.phase12.runtime import REPO, read, sha, write

from . import __main__ as pipeline

SOURCE_CARD = "https://huggingface.co/datasets/ai-habitat/habitat_test_scenes"
APARTMENT_HASH = "c0b1314d1b948170e4110d1cf1a001c54ef02788092d49586ad73591b871785e"


def summarize(run):
    report = read(run / "design/geometry.json")
    keep = ("scene", "seed", "footprint", "mapping", "partition_check", "query_band_counts",
            "candidates", "candidate_dispositions", "segment_pair_gaps_m", "query_n", "gallery_n",
            "mapping_n", "query_poses_sha256", "candidate_pool_sha256", "gallery_poses_sha256",
            "mapping_poses_sha256", "elapsed_s", "historical_list_hashes")
    result = {name: report[name] for name in keep if name in report}
    result["design_sha256"] = sha(run / "design/geometry.json")
    result["query_band_counts"]["no_same_heading"] = 0
    result["segments"] = []
    for row in report["segments"]:
        observations = row["metrics"]
        segment = {name: row[name] for name in ("selected_segment", "ordinal", "heading_deg", "track_deg",
                                                "length_m", "minimum_camera_gap_m")}
        for key in ("nearest_same_heading_m", "nearest_gallery_rotation_deg", "visible_overlap", "query_z_median_m"):
            values = [value[key] for value in observations if value[key] is not None]
            segment[key + "_median"] = median(values) if values else None
        segment["rays_gt_10m"] = sum(value["query_z_gt_10m"] for value in observations)
        result["segments"].append(segment)
    result["camera_triangles_check_N"] = len(report["camera_checks"])
    return result, report


def snapshot(root):
    out = REPO / "study/phase17/evidence/scene"
    out.mkdir(parents=True, exist_ok=True)
    room = root / pipeline.ROOTS["room17"]
    route = root / pipeline.ROOTS["route17"]
    new, detail = summarize(room)
    old, _ = summarize(route)
    alternate_asset = room / "source/apartment_1.glb"
    if sha(alternate_asset) != APARTMENT_HASH:
        raise ValueError("Alternate scene source bytes differ from the release receipt")
    build = read(room / "model/audit.json")
    gallery = read(room / "gallery/manifest.json")
    calibration = read(room / "calibration.json")
    reopen = read(room / "package/reopen.json")
    actual_mapping = read(room / "mapping/manifest.json")
    receipt = {
        "source_attempts": [
            {"file": "van-gogh-room.glb", "decision": "selected", "world": detail["world"],
             "author": "ruslans3d", "original_license": "CC BY 4.0",
             "original_model": "https://sketchfab.com/3d-models/van-gogh-room-311d052a9f034ba8bce55a1a8296b6f9",
             "habitat_attribution": "https://github.com/facebookresearch/habitat-sim#license",
             "distribution_license": "CC BY-NC 4.0", "distribution_card": SOURCE_CARD,
             "bytes": (room / "source/van-gogh-room.glb").stat().st_size},
            {"file": "apartment_1.glb", "decision": "not selected", "sha256": APARTMENT_HASH,
             "bytes": alternate_asset.stat().st_size, "distribution_card": SOURCE_CARD,
             "qualification_note": "Pinned release tree names apartment_1; publisher card names apartment_0."},
        ],
        "room17": new,
        "route17": old,
        "room17_a": {
            "fusion": build,
            "build_capture_sha256": sha(room / "mapping/manifest.json"),
            "build_camera_sha256": actual_mapping["plan_sha256"],
            "build_input_count": len(actual_mapping["frames"]),
            "build_input_low": sum(r["height_m"] == .18 for r in actual_mapping["frames"]),
            "build_input_high": sum(r["height_m"] == 1.4 for r in actual_mapping["frames"]),
            "build_input_empty": [r["id"] for r in actual_mapping["frames"] if not r["build_valid"]],
            "reopen": reopen,
            "local_gallery_manifest_sha256": sha(room / "gallery/manifest.json"),
            "local_gallery_eligible": gallery["total"] - gallery["empty"],
            "local_gallery_valid_pixels": sum(row["valid"] for row in gallery["frames"]),
            "local_gallery_image_pixels": gallery["total"] * 640 * 480,
            "calibration": {key: value for key, value in calibration.items() if key != "checks"},
            "calibration_sha256": sha(room / "calibration.json"),
        },
    }
    write(out / "design.json", receipt)
    print("TRACKED", out / "design.json", sha(out / "design.json"), flush=True)
