"""Validate the common visual packages and collect the completed native film evidence."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from PIL import Image

from scripts.phase9.visual.input_data import digest

ARMS = ("M-GS-old", "M-GS-new", "M-RGB")
GIB = 1024**3


def read(path):
    return json.loads(path.read_text())


def assets(display, layout, arm):
    common = None
    report = {}
    for name in dict.fromkeys(("M-GS-old", "M-RGB", arm)):
        root = display/name
        packet = read(root/"package_receipt.json")
        if packet["representation"] != name or packet["layout_sha256"] != digest(layout):
            raise ValueError(f"Wrong texture representation or common UV layout in {root}")
        declared = packet["sha256"]
        exact = {filename: digest(root/filename) for filename in declared}
        if declared != exact:
            raise ValueError(f"The USD package hash differs in {root}")
        texture = exact.pop("appearance.png")
        with Image.open(root/"appearance.png") as texture_file:
            if texture_file.size != (4096, 4096):
                raise ValueError(f"Expected a 4K appearance map in {root}")
        if common is not None and exact != common:
            raise ValueError(f"A non-texture asset differs in the paired USD package {root}")
        common = exact
        report[name] = {"appearance_sha256": texture, "scene": str((root/"scene.usda").resolve())}
    print(json.dumps({"stage_packages": report, "layout_sha256": digest(layout), "common_assets": common}, indent=2))


def budget(film):
    usage = sum(os.lstat(Path(root)/filename).st_blocks*512
                for root, _, files in os.walk(film) for filename in files)
    free = shutil.disk_usage(film).free
    reserve = 3*GIB
    print(f"Film tree {usage/GIB:.2f} GiB, filesystem free {free/GIB:.2f} GiB, reserving 3 GiB for this take")
    if usage + reserve > 24*GIB or free - reserve < 50*GIB:
        raise ValueError("The next take would exceed the film storage or filesystem reserve")


def detach(root, task, arguments):
    root = root.resolve()
    jobs = root/"jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "-" + task
    log = jobs/f"{stem}.log"
    status = jobs/f"{stem}.status"
    env = dict(os.environ, PHASE10_FORMAL_DIR=str(root), PHASE10_JOB_STATUS=str(status))
    cmd = [str(Path(__file__).resolve().with_name("formal.sh")), task, *arguments]
    with log.open("x") as stream:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
    job = {"pid": proc.pid, "command": cmd, "log": str(log), "exit_status_file": str(status)}
    (jobs/f"{stem}.json").write_text(json.dumps(job, indent=2) + "\n")
    print(json.dumps(job, indent=2))


def endpoint(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def summarize(root, arm, rationale):
    appearance = root/"native_metrics/appearance.json"
    quality = read(appearance)
    stats = {}
    for name in ARMS:
        take = root/"takes"/name
        verification = root/"verified"/name
        pose = read(take/"physics_validation.json")
        pixels = read(verification/"audit/take_audit.json")
        output = verification/"media"
        capture = read(take/"capture_receipt.json")
        if capture["mode"] != "record" or name != capture["arm"]:
            raise ValueError(f"Expected a full live take for {name}")
        stats[name] = {"scene": str(take.resolve()), "status": pixels["status"], "frames_n": capture["frame_count"],
                       "end_tick": capture["end_tick"], "coverage": pixels["coverage_totals"],
                       "cad": {key: pixels["distributions"][key] for key in ("cad_visible_fraction", "cad_visible_height_px",
                                                                            "cad_edge_clearance_px")},
                       "static_environment_temporal": pixels.get("static_environment_temporal"),
                       "physics": {key: pose["native_metrics"][key] for key in ("path_length_m", "duration_s",
                                   "tracking_rmse_m", "end_error_m", "min_map_swept_clearance_m", "guard_stops_n")},
                       "physics_receipt": endpoint(take/"physics_validation.json"),
                       "frame_ledger": endpoint(take/"native_frames.jsonl"),
                       "native_png_directory": str((take/"frames").resolve()),
                       "native_capture": endpoint(take/"capture_receipt.json"),
                       "native_audit": endpoint(verification/"audit/take_audit.json"),
                       "clean_mp4": endpoint(output/"native_clean.mp4"),
                       "technical_mp4": endpoint(output/"native_technical.mp4"),
                       "media_receipt": endpoint(output/"media_receipt.json")}
    comparisons = root/"comparison"
    selected_capture = root/"takes"/arm
    selected_config = read(selected_capture/"film_config.json")
    with (selected_capture/"native_frames.jsonl").open() as frames:
        render = json.loads(frames.readline())["render"]["render_configuration"]
    report = {"film_arm": arm, "selection_rationale": rationale, "renderer": "Isaac Sim 5.0.0 native Hydra RTX",
              "representation": "Measured TSDF UV mesh with a 4096×4096 emissive sRGB color map",
              "native_resolution_px": [1920, 1080], "native_fps": 30, "physx_tick_rate_hz": 120,
              "render_readback": render, "camera_plan_sha256": selected_config["camera_plan_sha256"],
              "common_uv_layout_sha256": selected_config["layout_sha256"],
              "native_appearance": quality, "native_appearance_receipt": endpoint(appearance),
              "takes": stats,
              "old_new_comparison_mp4": endpoint(comparisons/"native_old_new.mp4"),
              "comparison_receipt": endpoint(comparisons/"media_receipt.json")}
    temporary = root/".film_metrics.pending.json"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    temporary.replace(root/"film_metrics.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("assets")
    a.add_argument("display", type=Path)
    a.add_argument("layout", type=Path)
    a.add_argument("arm", choices=ARMS)
    b = sub.add_parser("budget")
    b.add_argument("film", type=Path)
    d = sub.add_parser("detach")
    d.add_argument("root", type=Path)
    d.add_argument("task", choices=("preview", "capture", "verify", "score", "compare", "summarize"))
    d.add_argument("arguments", nargs="*")
    s = sub.add_parser("summarize")
    s.add_argument("root", type=Path)
    s.add_argument("arm", choices=ARMS)
    s.add_argument("rationale")
    options = vars(p.parse_args())
    {"assets": assets, "budget": budget, "detach": detach, "summarize": summarize}[options.pop("command")](**options)
