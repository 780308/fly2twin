"""Copy compact P4 tables and index the verified original run artifacts."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def identity(path):
    return {"path": str(path), "sha256": sha(path)}


def normalized_timestamp(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def field(path, key):
    for line in path.read_text().splitlines():
        if line.strip().startswith(key + ":"):
            return line.strip().removeprefix(key + ":").strip()
    raise ValueError(f"Missing {key} in {path}")


def package(run, here):
    evidence = here / "evidence"
    evidence.mkdir(exist_ok=True)
    tables = ("new_arms.csv", "historical_4m.csv", "historical_published_4m_intervals.csv",
              "seed_and_ci.csv", "paired_deltas.csv", "fscore_rankings.csv", "budget_changes.csv")
    for name in tables:
        shutil.copy2(run / "summary" / name, here / name)
    for name in ("summary/bootstrap_readback_and_decision.json", "results/M5_inputs.json"):
        shutil.copy2(run / name, evidence / Path(name).name)
    shutil.copy2(run / "sampling_and_rank.png", here / "sampling_and_rank.png")

    receipt = {
        "run_directory": str(run), "run_git_identity": identity(run / "run_identity.txt"),
        "frozen_input_preflight": identity(run / "preflight.json"),
        "stage_receipts": [], "independent_review_status": "pending",
    }
    start_times, end_times = [], []
    for entry in sorted((run / "logs").glob("*.meta")):
        values = {"stage": entry.stem, "source_shas": []}
        for line in entry.read_text().splitlines():
            match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
            if match:
                path = Path(match[2])
                if sha(path) != match[1]:
                    raise ValueError(f"Run source SHA differs after scoring: {path}")
                values["source_shas"].append({"file": str(path), "sha256": match[1]})
            elif "=" in line:
                key, value = line.split("=", 1)
                values[key] = int(value) if key == "exit_code" else value
        if values["exit_code"] != 0:
            raise ValueError(f"Failed stage, leaving all receipts in original run: {entry}")
        start_times.append(normalized_timestamp(values["started_utc"]))
        end_times.append(normalized_timestamp(values["finished_utc"]))
        time_path = entry.with_suffix(".time")
        values["elapsed_gnu_time"] = field(time_path, "Elapsed (wall clock) time (h:mm:ss or m:ss)")
        values["max_rss_gnu_time_kib"] = int(field(time_path, "Maximum resident set size (kbytes)"))
        values["time_file_exit_code"] = int(field(time_path, "Exit status"))
        if values["time_file_exit_code"] != values["exit_code"]:
            raise ValueError(f"Process exit receipt mismatch: {time_path}")
        values["logs"] = {s: identity(entry.with_suffix("." + s)) for s in ("meta", "stdout", "stderr", "time")}
        if entry.stem.startswith("base_"):
            dirname = run / "results/arms"
            values["arm_output"] = {s: identity(dirname / f"{entry.stem}.{s}") for s in ("json", "npz")}
            row = json.loads((dirname / f"{entry.stem}.json").read_text())
            if values["arm_output"]["npz"]["sha256"] != row["blocks_sha256"]:
                raise ValueError(f"Per-arm NPZ SHA was not preserved: {entry}")
            values["measure_wall_seconds"] = row["wall_seconds"]
            values["measure_peak_rss_mib"] = row["peak_rss_mib"]
        receipt["stage_receipts"].append(values)
    if sum("arm_output" in stage for stage in receipt["stage_receipts"]) != 12:
        raise ValueError("Expected 12 complete area measurement receipts")
    receipt["start_utc"] = min(start_times).isoformat()
    receipt["finish_utc"] = max(end_times).isoformat()
    manifest = run / "run_artifacts.sha256"
    with manifest.open("w") as out:
        for path in sorted(run.rglob("*")):
            if path.is_file() and path != manifest:
                out.write(f"{sha(path)}  {path.relative_to(run)}\n")
    receipt["run_artifact_manifest"] = identity(manifest)
    (evidence / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    package(parser.parse_args().run, Path(__file__).resolve().parent)
