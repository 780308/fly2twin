"""Index interrupted, repeated and completed Phase IX runs without changing their contents."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "study/phase9/2026-12-11"
SUP = DOC / "supplement"
FAILURES = {
    "native_probe_001": "failed: wrapper returned zero without RGB",
    "native_probe_002": "failed: empty cube RGB; interrupted before wrapper close",
    "native_probe_003": "failed: 12 empty RGB samples",
    "native_probe_004": "failed: private display lacked GLX",
    "native_probe_005": "timed out during graphics warmup; no complete wrapper trailer",
    "native_probe_006": "failed particle visibility; cube positive",
    "native_probe_007": "failed particle visibility; same-camera TSDF positive",
    "native_probe_008": "failed particle visibility; PathTracing and explicit material",
    "native_t0_package_001": "failed before asset copy: Python hash helper",
    "outdoor_cpu_001": "failed at result serialization; retained intermediate arrays",
    "completion_delivery_001": "superseded: nested viewer URL repair",
    "completion_delivery_002": "verified; superseded by asset-inclusive package",
    "floor9_001": "reserved before interruption; no experiment started",
    "outdoor_001": "reserved before interruption; no experiment started",
    "t3_eval_001_visual_review": "reserved; inspection in viewer and independent review",
    "completion_http_001": "HTTP 200 startup only; process ended",
    "completion_http_002": "HTTP 200 local preview; availability limited to serving process",
}
OUTCOMES = {
    "t3_fit_001": "completed before interruption: 2000 steps, 977383 SH3 Gaussians",
    "t3_eval_001_score": "PASS: 5/5 preregistered visual gates on 91 new frames",
    "t3_spz_001": "PASS: lossy SPZ decoded and independently checked against full PLY",
    "native_t3_physx_001": "PASS: 1.517112 m, 2408 states",
    "native_t3_physx_002": "PASS: 1.517112 m independent repeat",
    "native_t3_pair_001": "PASS: T0/T3 absolute and paired motion gates",
    "native_t3_pair_002": "PASS: independent repeat of matched motion",
    "native_t0_film_001": "PASS: 482 native frames on measured scene",
    "native_t3_surface_film_001": "PASS: 482 native frames on measured surface with local T3 colors",
    "floor9_002": "completed: both windows fail all four calibration gates",
    "floor9_003": "reproduced: diagnosed; RGB-LiDAR binding blocked",
    "outdoor_cpu_002": "completed: local scale partial, joint navigation blocked",
    "outdoor_cpu_003": "reproduced: 88 point archives identical",
    "review_001": "raw image binding and breakpoint clock checks completed",
    "review_002": "independent numerical, raw sensor, solver, visibility and bundle readback completed",
    "completion_delivery_003": "PASS: 1424 checksums, offline HTTP and relocated assets",
    "completion_archive_001": "PASS: ZIP CRC and SHA",
    "completion_http_003": "HTTP 200, 24-hour loopback preview",
}
WITNESSES = (
    "receipt.json", "probe_receipt.json", "probe_exception.txt", "capture_receipt.json",
    "composition_receipt.json", "motion_pair.json", "physics_validation.json", "media_receipt.json",
    "composite_receipt.json", "background_receipt.json", "bake_receipt.json", "appearance.json",
    "spz_receipt.json", "archive.sha256", "artifacts.sha256", "delivery_003_independent.json",
    "outdoor1_raw_binding_receipt.json", "reproduction_receipt.json", "results.json",
    "score/score_receipt.json", "browser_receipt.json", "viewer_receipt.json",
    "evaluation.json", "render_receipt.json", "train/train_stats.json", "freeze_receipt.json",
    "identity.sha256", "package_receipt.json", "275.npz", "old_server_verify.log",
    "inputs.sha256", "frozen_execution.json", "check.txt", "kit.log",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def first_file(folder, names):
    return next((folder / name for name in names if (folder / name).is_file()), None)


def load(path):
    return json.loads(path.read_text()) if path and path.suffix == ".json" else {}


def utc(seconds):
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat(timespec="seconds")


def read(folder, *names):
    path = first_file(folder, names)
    return path.read_text().strip() if path else ""


def recipe(name):
    if name.startswith("floor9"):
        return SUP/"floor9/reproduce.md", SUP/"floor9/protocol.md"
    if name.startswith("outdoor") or name == "review_001":
        return SUP/"outdoor/reproduce.md", SUP/"outdoor/protocol.md"
    if name.startswith("t3_"):
        return SUP/"t3/reproduce.md", SUP/"t3/protocol.json"
    if name == "review_002":
        return SUP/"review/README.md", SUP/"decision/acceptance.md"
    if name.startswith(("native", "tum_t3_")):
        return SUP/"motion/reproduce.md", DOC/"P0_tum_3dgs/configs/tum_motion_gates.json"
    return DOC/"PHASE9_EXECUTION_LOG.md", REPO/"plan9.md"


def extra_inputs(name, root, history):
    model = root/"t3_fit_001/export/gaussians.ply"
    if name.startswith("native_probe_"):
        return []
    if name.startswith("native_t0_") or name.startswith("native_t3_") or name.startswith("tum_t3_"):
        inputs = [history/"eng_t0_assets_002/package_receipt.json", history/"visual_t2_eng_camera_002/shot_sequence.json"]
        if "t3" in name:
            inputs.append(model)
        if "film" in name or "media" in name or "physx" in name or "pair" in name or "composite" in name:
            inputs.append(history/"eng_t0_physx_001/trajectory_tum_patrol.csv")
        return inputs
    if name.startswith("floor9"):
        return [root/"floor9_003/high/capture_receipt.json", root/"floor9_003/low/capture_receipt.json"]
    if name.startswith("outdoor_cpu"):
        return [root/"outdoor_cpu_002/frozen_execution.json", root/"review_001/outdoor1_raw_binding_receipt.json"]
    if name.startswith("completion_delivery"):
        return [history/"delivery_001/artifacts.sha256", root/"t3_eval_001_score/evaluation.json",
                root/"native_t3_surface_media_001/media_receipt.json", root/"outdoor_cpu_002/results.json"]
    if name.startswith("completion_archive") or name.startswith("completion_http"):
        return [root/"completion_delivery_003/artifacts.sha256"]
    if name == "t3_spz_001":
        return [model]
    return []


def register(history, root):
    table = DOC/"experiment_registry.csv"
    with table.open() as stream:
        data = csv.DictReader(stream)
        fields = data.fieldnames
        rows = [row for row in data if not row["run_id"].startswith("completion/")]
    input_index = SUP/"run_inputs.json"
    identities = {}
    new = []
    skipped = ("session_recovery_", "native_rtx_cache_")
    for folder in sorted(root.iterdir()):
        name = folder.name
        if not folder.is_dir() or name.startswith(skipped) or name.endswith("_record"):
            continue
        witness = first_file(folder, WITNESSES)
        wrapper = first_file(root/(name+"_record"), ("receipt.json",))
        recorded = load(wrapper)
        instructions, protocol = recipe(name)
        inputs = []
        source_manifest = first_file(folder, ("inputs.sha256","identity.sha256","raw_inputs.sha256","frames.csv"))
        if source_manifest:
            inputs.append(source_manifest)
        if wrapper:
            inputs.append(wrapper)
        if any(folder.iterdir()):
            inputs.extend(extra_inputs(name, root, history))
        identities[name] = {os.path.relpath(p, history): sha(p) for p in inputs}
        when = witness.stat().st_mtime if witness else folder.stat().st_mtime
        start = recorded.get("started_at_utc") or read(folder,"start_utc.txt")
        finish = recorded.get("finished_at_utc") or read(folder,"finish_utc.txt","end_utc.txt")
        sensor = load(first_file(folder, ("high/capture_receipt.json", "results.json")))
        base = (recorded.get("source_head") or read(folder,"git_sha.txt","source_commit.txt")
                or sensor.get("commit") or sensor.get("git"))
        provenance = "per-run recorded HEAD; see working-source fingerprints"
        if not base:
            # copy2 preserves source mtimes, so use the run directory when metadata is missing.
            asof = start or utc(folder.stat().st_mtime)
            base = subprocess.check_output(["git","-C",str(REPO),"rev-list","-1","--before="+asof,"HEAD"],text=True).strip()
            provenance = "branch commit inferred at directory timestamp; recipe and working-source hashes govern"
        environment = wrapper or first_file(folder, ("image_id.txt","isaac_image_id.txt","high/capture_receipt.json","results.json","docker.txt"))
        row = dict(run_id="completion/"+name, base_source_commit=base, status=FAILURES.get(name, OUTCOMES.get(name, "recorded")),
                   commit_provenance=provenance, start_utc=start, finish_utc=finish,
                   last_evidence_utc=utc(when), witness_mtime_utc=utc(when),
                   command_or_recipe=recorded.get("command") or read(folder,"command.sh") or str(instructions.relative_to(REPO)),
                   config_or_protocol_sha256=recorded.get("config_sha256") or sha(protocol),
                   input_manifest=os.path.relpath(input_index,history), input_manifest_sha256="",
                   env_record=os.path.relpath(environment or root/"resume_inventory_001/docker.txt",history),
                   stage_run_index=os.path.relpath(wrapper or folder,history),
                   receipt=os.path.relpath(witness,history) if witness else "",
                   receipt_sha256=sha(witness) if witness else "")
        new.append(row)
    input_index.write_text(json.dumps(identities, indent=2, ensure_ascii=False)+"\n")
    for row in new:
        row["input_manifest_sha256"] = sha(input_index)
    with table.open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows+new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history",type=Path)
    parser.add_argument("completion",type=Path)
    args = parser.parse_args()
    register(args.history.resolve(),args.completion.resolve())
