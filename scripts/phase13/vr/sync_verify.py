"""Verify two blocking observations against the full dry route and offline camera replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .record import write_json
from .render import fingerprint, read_view_json
from .sync_hook import TICKS


def check(args):
    native = args.run / "execution"
    replies = args.run / "replies"
    worker = read_view_json(replies / "worker_manifest.json")
    baseline_report = read_view_json(args.baseline / "physics_validation.json")
    actual_report = read_view_json(native / "physics_validation.json")
    offline_report = read_view_json(args.offline / "render_manifest.json")
    offline_rows = {row["tick"]: row for row in offline_report["frames"]}
    events = [json.loads(line) for line in (native / "synchronous_sensor.jsonl").read_text().splitlines()]
    expected_events = [(name, tick + offset) for tick in TICKS
                       for name, offset in (("requested", 0), ("received", 0),
                                            ("next_solver_begin", 1), ("next_solver_result", 1))]
    event_signature = [(row["event"], row["tick"]) for row in events]
    events_by_key = {(row["event"], row["tick"]): row for row in events}
    route_files = ("trajectory_tum_patrol.csv", "rigid_link_poses.jsonl", "contacts_tum_patrol.csv")
    file_pairs = {}
    for file in route_files:
        baseline, actual = fingerprint(args.baseline / file), fingerprint(native / file)
        file_pairs[file] = {"baseline": baseline, "actual": actual, "sha_match": baseline["sha256"] == actual["sha256"]}
    status = {"baseline": baseline_report["status"], "actual": actual_report["status"],
              "criteria_same": baseline_report["criteria"] == actual_report["criteria"],
              "assets_same": baseline_report["stage_assets_sha256"] == actual_report["stage_assets_sha256"],
              "samples_baseline": baseline_report["native_metrics"]["samples_n"],
              "samples_actual": actual_report["native_metrics"]["samples_n"],
              "actual_criteria": actual_report["criteria"]}
    if event_signature != expected_events:
        raise ValueError(f"Expected synchronous event order differs: {event_signature}")
    results = []
    for tick in TICKS:
        frame_id = f"t{tick:04d}"
        requested, received = (events_by_key[(name, tick)] for name in ("requested", "received"))
        next_begin, next_result = (events_by_key[(name, tick+1)] for name in ("next_solver_begin", "next_solver_result"))
        request = fingerprint(args.run / "requests" / f"{frame_id}.json")
        reply_file = replies / f"{frame_id}.json"
        reply = read_view_json(reply_file)
        reference = offline_rows[tick]
        reply_id = fingerprint(reply_file)
        image = replies / reply["image"]
        reference_image = args.offline / reference["image"]
        request_sha_ok = request["sha256"] == requested["request_sha256"] == received["request_sha256"] == reply["request_sha256"]
        reply_sha_ok = reply_id["sha256"] == received["receipt_sha256"]
        image_sha_ok = received["image_sha256"] == reply["sha256"] == fingerprint(image)["sha256"]
        with Image.open(image) as rgb, Image.open(reference_image) as offline_rgb:
            if rgb.mode != "RGB" or rgb.size != (reference["width"], reference["height"]):
                raise ValueError(f"Unexpected RGB format at {tick}")
            live_rgb = np.asarray(rgb, dtype=np.int16)
            ref_rgb = np.asarray(offline_rgb, dtype=np.int16)
        max_c2w_error = float(np.max(np.abs(np.asarray(reply["c2w"]) - reference["c2w"])))
        delta = np.abs(live_rgb - ref_rgb)
        monotonic = {"request": requested["monotonic_ns"], "worker_receive": reply["received_monotonic_ns"],
                     "render_complete": reply["rgb_ready_monotonic_ns"], "png_ready": reply["png_ready_monotonic_ns"],
                     "receipt": received["monotonic_ns"], "next_step_begin": next_begin["monotonic_ns"],
                     "next_step_complete": next_result["monotonic_ns"]}
        times = list(monotonic.values())
        ordered = times == sorted(times) and monotonic["receipt"] < monotonic["next_step_begin"]
        unchanged_tick = received["tick_after_wait"] == tick
        same_intrinsics = all(reference[key] == reply[key] for key in ("K", "width", "height", "timestamp_s"))
        results.append({"tick": tick, "request": request, "reply": reply_id, "image": fingerprint(image),
                        "request_sha_match": request_sha_ok, "reply_sha_match": reply_sha_ok, "image_sha_match": image_sha_ok,
                        "same_intrinsics_and_timestamp": same_intrinsics,
                        "timing_in_order": ordered, "unchanged_tick_while_waiting": unchanged_tick,
                        "monotonic_ns": monotonic, "blocking_wait_ms": received["wait_s"] * 1000,
                        "worker_observation_ms": reply["observation_ms"], "worker_png_ms": reply["png_ms"],
                        "c2w_max_abs_delta": max_c2w_error, "rgb_mae_dn": float(delta.mean()),
                        "different_pixels": int(np.count_nonzero(np.any(delta, axis=2))),
                        "passed": (request_sha_ok and reply_sha_ok and image_sha_ok and ordered and unchanged_tick
                                   and same_intrinsics and max_c2w_error <= 1e-6)})
    passed = (worker["state"] == "PASS" and status["baseline"] == status["actual"] == "PASS"
              and status["criteria_same"] and status["assets_same"] and status["samples_baseline"] == status["samples_actual"]
              and all(row["sha_match"] for row in file_pairs.values()) and all(x["passed"] for x in results))
    return {"state": "PASS" if passed else "FAIL", "worker_preload_s": worker["preload_s"],
            "baseline_wall_s": baseline_report["elapsed_wall_s"], "sync_simulation_wall_s": actual_report["elapsed_wall_s"],
            "timing_clock": "CLOCK_MONOTONIC (host and container)", "frame_count": len(results),
            "frames": results, "physical_run": status, "physical_output_comparison": file_pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "baseline", "offline", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        report = check(args)
    except (KeyError, OSError, ValueError) as exc:
        report = {"state": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    write_json(args.report, report)
    return 0 if report["state"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
