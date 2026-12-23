"""Index subsidiary job receipts without publishing command lines or full machine logs."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

from .delivery import checked, read, sha


def collect(root):
    files = {}
    jobs = []

    def preserve(path):
        p = Path(path)
        name = str(p.relative_to(root) if p.is_absolute() else p)
        if name not in files:
            f = checked(root, name)
            files[name] = {"sha256": sha(f), "bytes": f.stat().st_size}
        return name

    def add(kind, name, record, data, log=None, pointer=None):
        def first(*keys):
            return next((data[k] for k in keys if k in data), None)

        row = dict(kind=kind, name=name, pid=first("main_pid", "pid"),
                   exit_code=first("exit_code", "exit"), receipt=preserve(record))
        if pointer:
            row["location"] = pointer
        if log:
            row["log"] = preserve(log)
        for k in ("status", "driver_pid", "encoder_pid", "recorder_pid"):
            if k in data:
                row[k] = data[k]
        if "pid" in data and "main_pid" in data and data["pid"] != data["main_pid"]:
            row["child_pid"] = data["pid"]
        row["start"] = first("started", "started_utc", "start_utc", "start")
        row["seconds"] = first("seconds", "wall_seconds", "wall_s", "elapsed_s", "elapsed_seconds", "combined_s")
        row["command_field"] = next((k for k in ("argv", "command", "invocation", "cmd") if k in data), None)
        jobs.append(row)

    # The shell wrappers also record unsuccessful attempts. An open wrapper is not a receipt.
    for p in sorted(root.glob("ops/*/command.sh")):
        d = p.parent
        if not (d/"exit").exists():
            continue
        f = {k: (d/k).read_text().strip() for k in ("pid", "exit", "start", "end")}
        for k in f:
            preserve(d/k)
        for k in ("pid", "exit"):
            f[k] = int(f[k])
        if (d/"time").is_file():
            preserve(d/"time")
        add("shell", d.name, p, f, d/"log")
        jobs[-1].update(end=f["end"], command_field="file")
    for p in sorted(root.glob("ops/cold_001/runs/*/run_001/logs/*/attempt.json")):
        a = read(p)
        scene = p.parents[3].name
        add("cold", scene+"_"+a["operation"], p, a, root/f"ops/cold_001/{scene}.{a['operation']}.log")
    for p in sorted(root.glob("ops/*/*/attempt.json")):
        add("score_vr", str(p.parent.relative_to(root)), p, read(p), p.parent/"log.txt")
    for p in sorted(root.glob("vr/*/logs/*.json")):
        d = read(p)
        add("vr", p.parents[1].name+"/"+p.stem, p, d, d["log"])
    for p in sorted(root.glob("review/*/*.job.json")):
        d = read(p)
        add("review", p.parent.name+"/"+p.name[:-9], p, d, d["stdout"])
    reviews = [preserve(p) for p in sorted(root.glob("review/*/RESULTS.md"))]
    for p in sorted(root.glob("*/*/jobs.jsonl")):
        starts = {}
        for num, line in enumerate(p.read_text().splitlines(), 1):
            d = json.loads(line)
            if d.get("event") == "started":
                starts[d["pid"]] = d["utc"]
                continue
            if "utc" in d:
                d["start"] = starts.pop(d["pid"])
            add(p.parents[1].name, p.parent.name+"/"+(d.get("name") or d["step"]),
                p, d, d["log"], f"line {num}")
        if starts:
            raise ValueError(f"Missing process exits in {p}")
    for p in sorted(root.glob("fr1/film_*/film.json")):
        add("movie", p.parent.name, p, read(p), root/f"ops/preflight_001/{p.parent.name}.log")
    for p in sorted(root.glob("physical/wheel_*/*/record.json")):
        add("wheel", p.parents[1].name+"/"+p.parent.name, p, read(p), p.parent/"driver.log")
    for p in sorted(root.glob("physical/oriented_001/*/compiler.json")):
        add("shape_compiler", p.parent.name, p, read(p), p.parent/"compiler.log")
        summary = p.parent/"summary.json"
        log = p.parent.with_suffix(".log")
        timing = re.search(r"wall_s=([0-9.]+) peak_rss_kib=[0-9]+ exit=(\d+)\s*$", log.read_text())
        if not timing:
            raise ValueError(f"No shape process receipt in {log}")
        add("shape", p.parent.name, summary,
            dict(read(summary), exit_code=int(timing[2]), seconds=float(timing[1])), log)
        jobs[-1]["exit_source"] = "log"
    for p in sorted(root.glob("ops/*/*/jobs.json")) + [root/"physical/low_views_001/jobs.json"]:
        for idx, j in enumerate(read(p)["jobs"]):
            if "arm" in j:
                add("low_views", j["arm"], p, j, p.parent/(j["arm"]+".log"), f"jobs[{idx}]")
            else:
                add("relocate", j["group"]+"/"+j["mode"], p, j, j["log"], f"jobs[{idx}]")
    p = root/"fr3/recovery_001/proof.json"
    for idx, j in enumerate(read(p)["steps"]):
        add("recovery", j["name"], p, j, p.parent/j["log"], f"steps[{idx}]")
    for pattern in ("physical/run_001/*/summary.json", "physical/run_001/*.log", "physical/*.log",
                    "ops/preflight_001/host.log", "ops/preflight_001/old_preflight.json",
                    "ops/cold_001/data/acquisition.json", "ops/fr3_train_interrupted_001/process.txt",
                    "ops/manual_001/from_manual.sh", "ops/figures_*/figures.json", "review/*/evidence.sha256",
                    "review/*/initial_evidence.sha256", "physical/visibility_001/*.json",
                    "physical/admission_001/summary.json", "delivery/handoff_001/bundles.json"):
        for p in sorted(root.glob(pattern)):
            preserve(p)
    return dict(root=str(root), source_sha256=sha(Path(__file__)), reports=reviews,
                count=dict(Counter(r["kind"] for r in jobs)),
                note="One row per available receipt. Nested jobs overlap wrappers. Null means unrecorded.",
                jobs=jobs, files=files)


def verify(root, report):
    for name, data in report["files"].items():
        p = checked(root, name)
        if p.stat().st_size != data["bytes"] or sha(p) != data["sha256"]:
            raise ValueError(f"Receipt changed: {name}")
    for key in report["reports"]:
        if key not in report["files"]:
            raise ValueError(f"Missing review digest: {key}")
    for j in report["jobs"]:
        for key in ("receipt", "log"):
            if key in j and j[key] not in report["files"]:
                raise ValueError(f"Not indexed: {j[key]}")
    if dict(Counter(j["kind"] for j in report["jobs"])) != report["count"]:
        raise ValueError("Incorrect job count")
    print(len(report["jobs"]), "receipts,", len(report["files"]), "files:", report["count"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--out", type=Path)
    task.add_argument("--verify", type=Path)
    a = cli.parse_args()
    root = a.root.resolve()
    if a.out:
        report = collect(root)
        verify(root, report)
        with a.out.open("x") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        verify(root, read(a.verify))
