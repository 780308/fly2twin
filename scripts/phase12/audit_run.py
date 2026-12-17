"""Condense the recorded calls, actual reads, data split, and resource samples.

This reads a completed run after CLI verify. It does not start stages or load a
GPU. The compact CSV and JSON can be checked into study/phase12.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess

from .runtime import REPO, fingerprint, read, sha, write
from .runner import validate_stage


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def images(rows):
    return {x[k] for x in rows for k in ("rgb", "depth")}


def csv_read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ledger(run):
    old = csv_read(run / "survey/frames.csv")
    train = images([row for row in old if row["training"] == "True"])
    dev1 = images([row for row in old if row["training"] == "False"])
    dev2 = images(csv_read(run / "survey/extra/frames.csv"))
    ensure((len(train), len(dev1), len(dev2)) == (724, 182, 182) and len(train | dev1 | dev2) == 1088,
           "Raw appearance rosters overlap or differ")
    depth = {x["depth_file"] for x in csv_read(run / "navigation/strict/input_depth_manifest.csv")}
    ensure(len(depth) == 1268 and not depth & dev1 and len(depth & dev2) == 91,
           "Engineering depth policy differs")
    selected = {x["raw_inputs"][k]["file"] for x in read(run / "sources/manifest.json")["records"]
                for k in ("rgb", "depth")}
    ensure(len(selected) == 204 and selected <= train, "Appearance source leaked outside training")
    return train, dev1, dev2, depth, selected


def audit_open(path, work, allow):
    # strace -yy -z records the actual file of a successful open, including
    # relative paths and symlink resolution. Include output writes in this audit.
    pat = re.compile(r" = \d+<(/[^>]+)>$")
    with path.open(errors="replace") as f:
        resolved = {m[1] for line in f if (m := pat.search(line.rstrip())) and m[1].startswith(work + "/")}
    unmatched = [item for item in resolved if not any(item == k or item.startswith(k+"/") for k in allow)]
    ensure(resolved and not unmatched, f"Unaccounted work-volume open in {path}: {unmatched[:5]}")
    return len(resolved)


def code_equivalence(digests, commits):
    """Prove which source bytes the actual stages used, even across packaging fixes."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO)

    target = git("rev-parse", "HEAD").decode().strip()
    # The driver and binding policy run above stage tracing.
    for name in ("__main__.py", "runner.py", "runtime.py", "stages.py", "server.json"):
        rel = "scripts/phase12/" + name
        actual = git("show", target + ":" + rel)
        for commit in commits - {target}:
            ensure(actual == git("show", commit + ":" + rel), "Driver or server recipe changed: " + rel)
        digests.setdefault(rel, hashlib.sha256(actual).hexdigest())
    for rel, digest in sorted(digests.items()):
        ensure(sha(REPO/rel) == digest == hashlib.sha256(git("show", target + ":" + rel)).hexdigest(),
               "Source bytes differ from the current Git tree: " + rel)
    return {"verified_against": target, "stage_heads": sorted(commits),
            "files": len(digests), "sha256_of_code_manifest": fingerprint(digests),
            "different_files": [], "scope": "Recorded stage source bytes plus runner, binding and server profile"}


def evidence(run, output):
    manifest = read(run / "run.json")
    cfg = manifest["config"]
    work = str(Path(cfg["work"]).resolve())
    allow = {str(run), manifest["raw"], str(Path(cfg["native_python"]).parents[1]),
             str(Path(cfg["cpu_python"]).parents[1])}
    allow.update(cfg[k] for k in ("metrics", "torch_home", "usd", "robot", "cuda"))
    train, dev1, dev2, depth, selected = ledger(run)
    attempts, rows, checks, code, changes, commits = [], [], {}, {}, {}, set()
    for file in sorted((run / "logs").glob("*/attempt.json")):
        job = read(file)
        commits.add(job["code"]["head"])
        attempts.append({key: job.get(key) for key in ("id", "operation", "status", "compare", "through",
                                                       "started", "updated", "elapsed_seconds", "wait_gpu_seconds",
                                                       "completed", "reused", "error")})
        for name in job["completed"]:
            stage = read(file.parent / (name+".json"))
            stamp = stage["code_at_launch"]
            commits.add(stamp["head"])
            for rel, digest in stage["code"].items():
                ensure(code.setdefault(rel, digest) == digest, "Inconsistent source for " + rel)
            if stamp["changes"]:
                changes[job["id"] + "/" + name] = stamp["changes"]
            before = stage.get("gpu_before", {}).get("free_mib", "")
            floor = stage.get("min_free_mib_sampled", "")
            row = {"job": job["id"], "stage": name, "started_utc": stage["started"], "seconds": stage["seconds"],
                   "reason": stage["reason"], "commit": stamp["head"], "clean": not stamp["changes"],
                   "parent_stages": " ".join(stage["parents"]), "files": len(stage["files"]),
                   "host_max_rss_KiB": stage["host_cost"]["max_rss_kib"] if stage["isolation"] == "bwrap" else "",
                   "gpu_free_before_MiB": before, "gpu_free_min_sampled_MiB": floor,
                   "work_paths_opened": "", "raw_rgb": "", "raw_depth": "",
                   "recorder_or_trace_sha256": "", "product": stage["product"], "log": stage["log"]}
            if stage["isolation"] == "bwrap":
                trace = file.parent / (name + ".opens")
                row["work_paths_opened"] = audit_open(trace, work, allow)
                row["recorder_or_trace_sha256"] = sha(trace)
                opened = read(file.parent / (name + ".inputs.json"))
                raw = {x for x in opened["raw"] if x.endswith(".png")}
                row.update(raw_rgb=sum(p.startswith("rgb/") for p in raw), raw_depth=sum(p.startswith("depth/") for p in raw))
                if name in {"seed", "train", "layout", "C0", "C1", "sources"}:
                    ensure(raw <= train, f"Appearance preparation opened development pixels in {name}")
                    if name in {"seed", "layout", "sources"}:
                        ensure(raw == (selected if name == "sources" else train), f"Incomplete input trace in {name}")
                if name == "navigation":
                    ensure(raw == depth, "Navigation opened a different raw roster")
            else:
                case = read(run / name / "case_spec.json")
                base = "navigation/base" if name == "dry" else "/".join(name.split("_")[-2:])
                assets = read(run / base / "package_receipt.json")["sha256"]
                ensure(case["assets"] == assets, f"Container asset manifest differs for {name}")
                ensure((run / name / "isaac_image_id.txt").read_text().strip() == cfg["image_id"], f"Isaac image differs in {name}")
                row["recorder_or_trace_sha256"] = sha(run / name / "case_spec.json")
            rows.append(row)

    for receipt in sorted((run / "state").glob("*.json")):
        item = read(receipt)
        why = validate_stage(run / receipt.stem, item, item["identity"])
        ensure(not why, f"Changed result or source in {receipt.stem}: {why}")
        for parent, digest in item["parents"].items():
            ensure(read(run / "state" / (parent+".json"))["product"] == digest, f"Stale input for {receipt.stem}")
        checks[receipt.stem] = item["product"]

    ensure(attempts and attempts[-1]["status"] == "complete" and attempts[-1]["operation"] == "verify",
           "First use the main CLI to verify the completed run")
    equivalent = code_equivalence(code, commits)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "stages.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    measures = {
        "id": run.name, "raw": manifest["raw"], "raw_files": len(read(run/"raw.json")),
        "raw_sha256": fingerprint(read(run / "raw.json")), "raw_rgbd_train": len(train)//2,
        "legacy_dev": len(dev1)//2, "extra_dev": len(dev2)//2, "overlap_files": len(train & (dev1|dev2)),
        "engineering_depth": len(depth), "engineering_legacy_dev_depth": len(depth & dev1),
        "engineering_extra_dev_depth": len(depth & dev2), "atlas_sources": len(selected)//2,
        "unexpected_work_volume_opens": 0,
        "code_comparison": equivalent, "local_edits_at_stage_launch": changes,
        "scope": "Full successful host opens on the masked work volume. Containers use run-specific read-only mounts and in-engine asset hashes.",
        "isaac_image": cfg["image_id"], "attempts": attempts, "stage_products": checks,
        "stages_csv_sha256": sha(output/"stages.csv"), "completed_stage_calls": len(rows),
    }
    write(output / "run.json", measures)
    print(f"{run.name}: {len(rows)} stage calls, {len(checks)} verified active products, {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence(args.run.resolve(strict=True), args.output.resolve())
