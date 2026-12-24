"""Check cold map reconstruction, reference sweeps, admissions and the shared PhysX run."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import fingerprint, read, sha, write
from .recheck import ROOT

GROUPS = ("H","M90")
SPLITS = ("dev","confirm","regression")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identical(roots, key):
    a,b = (root/key for root in roots)
    require(not a.samefile(b) and sha(a) == sha(b), f"Expected distinct, byte-identical results for {key}")
    return sha(a)


def drive(roots):
    records = [read(root/"record.json") for root in roots]
    for root,r in zip(roots,records):
        require(r["status"] == "PASS" and r["exit_code"] == 0 and r["cpu_only"] and
                all(r["physical"]["gates"].values()), "Incomplete protected drive")
        for name,digest in r["physical"]["hashes"].items():
            require(sha(root/"drive"/name) == digest, f"Drive record changed: {name}")
        for sample in r["camera"]["samples"]:
            require(sha(root/sample["image"]) == sample["sha256"], "Drive camera image drift")
            sample.pop("latency_ms")
        r["physical"].pop("hashes")
    for key in ("image","guard","input_sha256","physical"):
        require(records[0][key] == records[1][key], f"Drive changed: {key}")
    samples = [r["camera"]["samples"] for r in records]
    require(len(samples[0]) == 9 and samples[0] == samples[1],"Drive samples diverged")
    files = ("requests.json","drive/contacts_tum_patrol.csv","drive/trajectory_tum_patrol.csv",
             "drive/rigid_link_poses.jsonl","drive/case_spec.json")
    return dict(roots=list(map(str,roots)),identical={f:identical(roots,f) for f in files},requests=9,
                log_errors=[(root/"drive/kit.log").read_text(errors="replace").count("[Error]") for root in roots],
                elapsed_s=[r["combined_s"] for r in records],gates=records[0]["physical"]["gates"])


def survey(visual, arm, build):
    raw = visual/"inputs"/arm
    base = visual/"build"/arm/"survey"
    meta = read(base/"survey.json")
    require(meta.pop("dataset_root") == str(raw),f"Wrong survey source for {arm}")
    config = read(base/"protocol.json")
    require(sha(base/"protocol.json") == build.pop("fusion_protocol_sha256") and
            sha(raw/"manifest.json") == build["manifest_sha256"] == config["input_manifest_sha256"],
            f"Broken observation chain for {arm}")
    products = config["frozen_survey_sha256"]
    for name,h in products.items():
        require(sha(base/name) == h, f"Invalid frozen survey object {name}")
    products["survey.json"] = fingerprint(meta)  # only the already verified dataset root depends on the run
    return fingerprint(config)


def audit(roots,stage):
    reports = [read(p/stage/"audit.json") for p in roots]
    for root,rep in zip(roots,reports):
        require(rep["returncode"] == 0 and rep["stage_status"] in ("PASS","EXECUTED") and
                rep["bubblewrap"] and rep["writable_host_paths"] == [str(root/stage/"result")],
                f"Bad physical worker record for {stage}")
        for key,digest in rep.get("confirmation_outputs",{}).items():
            require(sha(root/stage/"result"/key)==digest, f"Unexpected confirmation result {stage}/{key}")
    a,b = (r["source_sha256"] for r in reports)
    changes = sorted(k for k in a.keys() | b.keys() if a.get(k)!=b.get(k))
    if "confirm" in stage:
        require(not changes and reports[0]["confirmation"]["mode"] == "official" and
                reports[1]["confirmation"]["mode"] == "cold_replay","Confirmation stage or code changed")
    return dict(seconds=[r["elapsed_s"] for r in reports],pid=[r["supervisor_pid"] for r in reports],
                recorded_source_changes=changes,audit=[sha(p/stage/"audit.json") for p in roots])


def compare(fresh, replay, second_drive):
    seal = read(ROOT/"confirmation.json")
    visual = (Path(seal["development_root"]),fresh)
    roots = (Path(seal["physical_root"]),replay)
    drives = (visual[0].parent/"drive_001",second_drive)
    for a,b in (visual,roots,drives):
        require(not a.samefile(b), "Independent runs must live in different directories")
    result = dict(visual=list(map(str,visual)),physical=list(map(str,roots)),drive=drive(drives),
                  workers={"freeze":audit(roots,"freeze")},builds={},splits={})
    parents = [{},{}]
    for arm in GROUPS:
        stage = f"build_{arm}"
        result["workers"][stage] = audit(roots,stage)
        folder = Path(stage)/"result"
        builds = []
        for v,root,parent in zip(visual,roots,parents):
            target = root/folder/"build.json"
            parent[arm] = sha(target)
            raw = read(target)
            raw.pop("seconds")
            raw["normalized_survey"] = survey(v,arm,raw)
            builds.append(raw)
        require(parents[0][arm] == seal["physical_builds"][arm] and builds[0] == builds[1],
                f"Different physical build for {arm}")
        assets = builds[0]["assets"]
        for key,h in assets.items():
            require(identical(roots,folder/key)==h, f"Physical asset drift for {arm}/{key}")
        result["builds"][arm] = dict(assets=assets,survey=builds[0]["normalized_survey"],
                                     manifests=[p[arm] for p in parents])
    checks = read(replay/"checksums.json")
    for split in SPLITS:
        refdir = f"reference_{split}/result"
        score = f"score_{split}/result"
        for stage in (f"reference_{split}",f"{split}_H",f"{split}_M90",f"score_{split}"):
            result["workers"][stage] = audit(roots,stage)
        table = identical(roots,f"{score}/paths.csv")
        paths = identical(roots,f"{refdir}/paths.json")
        candidates = identical(roots,f"freeze/result/{split}.json")
        examined = identical(roots,f"{refdir}/candidate_audit.json")
        require(table == checks[split] == sha(ROOT/f"evidence/physical/{split}_paths.csv"),
                "Physical CSVs differ from the published observations")
        clean = []
        for root,parent in zip(roots,parents):
            target = root/refdir/"reference.json"
            truth = read(target)
            truth.pop("seconds")
            metrics = read(root/score/"summary.json")
            require(truth["status"] == "PASS" and truth["candidates_sha256"] == candidates and
                    truth["paths_sha256"] == paths == metrics["paths_sha256"] and
                    metrics.pop("build_sha256") == parent and metrics.pop("reference_sha256") == sha(target)
                    and metrics["table_sha256"] == table, f"Wrong physical parents for {split}")
            digests = metrics.pop("predictions_sha256")
            predictions = {}
            for arm in GROUPS:
                file = root/f"{split}_{arm}/result/predictions.json"
                item = read(file)
                require(digests[arm] == sha(file) and item.pop("build_sha256") == parent[arm] and
                        item["paths_sha256"] == paths, f"Prediction used different assets/paths for {split}")
                item.pop("seconds")
                predictions[arm] = item
            clean.append((truth,metrics,predictions))
        require(clean[0] == clean[1], f"Reference or raw predictions changed for {split}")
        result["splits"][split] = dict(table=table,paths=paths,candidates=candidates,candidate_audit=examined,
                                     count=clean[0][1]["path_count"],normalized=fingerprint(clean[0]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("visual","physical","drive","out"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    require(not args.out.exists(),"Choose an unused output")
    result = compare(args.visual.resolve(),args.physical.resolve(),args.drive.resolve())
    write(args.out,result)
    print("Reproduced physical outputs", {k:v["count"] for k,v in result["splits"].items()})
