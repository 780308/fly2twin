"""Compare an independently replayed set of PhysX trajectories and contacts."""
import argparse
import hashlib
import json
from pathlib import Path


def checked_log(folder, case, name):
    path = folder / case[f"{name}_file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != case[f"{name}_sha256"]:
        raise ValueError(f"Log differs from the recorded SHA-256: {path}")
    return digest


def verify(first, repeat):
    original = json.loads((first / "physx_execution.json").read_text())
    reopened = json.loads((repeat / "physx_execution.json").read_text())
    if reopened["mode"] != "replay":
        raise ValueError("Second run must be an isolated replay")
    if original["model_files_sha256"] != reopened["model_files_sha256"]:
        raise ValueError("Replay opened a different model, stage or experiment")
    reference = {row["id"]: row for row in original["executions"]}
    cases = {}
    for case in reopened["executions"]:
        baseline = reference[case["id"]]
        files = {}
        for name in ("trajectory", "contact"):
            digest = checked_log(repeat, case, name)
            if digest != checked_log(first, baseline, name):
                raise ValueError(f"{case['id']} changed {name} SHA-256")
            files[f"{name}_sha256"] = digest
        if baseline["status"] != "PASS" or case["status"] != "PASS":
            raise ValueError(f"{case['id']} did not pass both runs")
        cases[case["id"]] = {"samples_n": case["samples_n"], "collision_samples_n": case["collision_samples_n"], **files}
    if not cases:
        raise ValueError("Replay did not cover any cases")
    return {"baseline": str(first), "isolated_replay": str(repeat), "model_files_sha256": reopened["model_files_sha256"],
            "cases_match_n": len(cases), "cases": cases, "status": "PASS"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.baseline, args.replay), indent=2))
