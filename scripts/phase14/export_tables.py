"""Project checked server run directories into small portable artifacts. No fitting or selection."""
import argparse
from collections import defaultdict
from pathlib import Path

from scripts.phase12.runtime import REPO, files, fingerprint, read, sha, write
from .counts import REQUIRED
from .task_table import export_tasks, rows, write as csv_write

MODELS = (*REQUIRED, "C_H", "C_M90")
EXTRA = ("A_H_high", "world")
RERENDER = ("A_H","A_M90","C_H","C_M90")
STUDY = REPO/"study/phase14"


def state(run, name):
    rec = read(run/"_state"/(name+".json"))
    if (rec["stage"] != name or rec["status"] != "complete" or rec["exit"] or
            rec["product"] != fingerprint([rec["identity"],rec["code"],rec["files"]])):
        raise ValueError(f"Not a checked product: {name}")
    return rec


def provenance(run, out, tables):
    lineage = dict(root=str(run), run=run.name, protocol=sha(STUDY/"protocol.md"), stages={})
    for p in sorted((run/"_state").rglob("*.json")):
        key = read(p)["stage"]
        rec = state(run,key)
        receipt = run/"_attempts"/rec["attempt"]/key
        if sha(p) != sha(receipt/"receipt.json"):
            raise ValueError("State disagrees with the original signed receipt")
        desc = dict(attempt=rec["attempt"], head=rec["source"]["head"], code=fingerprint(rec["code"]),
                    identity=rec["identity"], product=rec["product"], parents=rec["parents"], receipt=sha(p),
                    paths=sha(receipt/"reads.json"), output_manifest=fingerprint(rec["files"]))
        lineage["stages"][key] = desc
        fields = ("attempt","stage","start","end","pid","wrapper_pid","exit","seconds","worker_cpu_s",
                  "peak_rss_kib","read_count","disk_gib")
        record = {k:rec[k] for k in fields}
        stats = read(run/key/"stats.json") if key.startswith(("observe/","reload/")) else {}
        first = read(run/key/"reopen.json") if key.startswith("validate/") else stats
        training = (read(run/key/"receipt.json")["segments"] if key.startswith(("train/","pilot_C/")) else [])
        tables["costs"].append(dict(run=run.name,**record,source=desc["head"],product=desc["product"],
            gpu_start_free_mib=(rec["gpu"] or {}).get("free_mib"),
            peak_allocated_mib=max([t["peak_allocated_mib"] for t in training],default=stats.get("peak_mib")),
            peak_reserved_mib=max([t["peak_reserved_mib"] for t in training],default=stats.get("peak_reserved_mib")),
            load_s=first.get("load_s"), first_render_s=first.get("first_s"),
            n=stats.get("n"), render_s=stats.get("render_s"), empty=stats.get("empty"), errors=stats.get("errors")))
    write(out/"lineage.json",lineage)


def builds(run, labels, tables):
    rig = read(run/"rig/rig.json")
    pool = {r["id"]:r for r in read(run/"capture/build/data/manifest.json")["frames"]}
    groups = read(run/"lists/groups.json")
    if "A_G36" in labels:
        groups.update(read(run/"guide/groups.json"))
    for tag in labels:
        g = tag[2:]
        alias = g.removesuffix("_r")
        raw = run/"inputs"/alias/"manifest.json"
        picks = read(raw)["frames"]
        if [x["id"] for x in picks] != groups[alias] or len({x["site"] for x in picks}) != 362:
            raise ValueError("Missing observation or forbidden pair")
        for frame in picks:
            truth = pool[frame["id"]]
            if (not all(frame[k] == truth[k] for k in ("c2w","K","site","height_m")) or
                    not all(frame["sha256"][k] == truth["sha256"][k] for k in ("depth","rgb"))):
                raise ValueError("An acquisition was edited before use")
        if g == alias and tag.startswith("A"):
            tables["inputs"].extend(dict(run=run.name,group=g,id=f["id"],site=f["site"],
                rgb_sha256=f["sha256"]["rgb"],depth_sha256=f["sha256"]["depth"],
                sensor_s=pool[f["id"]]["seconds"],measured=pool[f["id"]]["build_valid"]) for f in picks)
        if tag.startswith("A"):
            build = read(run/"build"/g/"audit.json")
            reopened = read(run/"validate"/g/"reopen.json")
            if (build["input_sha256"] != sha(raw) or reopened["status"] != "PASS" or
                    reopened["motion"] != rig["motion_sha256"] or reopened["world"] != rig["registration_sha256"]
                    or reopened["rig_sha256"] != sha(run/"rig/rig.json")
                    or any(reopened["dependencies"][k] != h for k,h in rig["stage_dependencies"].items())):
                raise ValueError("Mixed visual and physical dependencies")
            costs = build["seconds"]
            detail = {k:v for k,v in build.items() if k not in ("scene","group","seconds","geometry")}
            tables["meshes"].append(dict(run=run.name,asset=tag,group=alias,**detail,**build["geometry"],
                inspect_s=costs["inspect"],fuse_s=costs["fuse"],layout_s=costs["layout"],
                atlas=reopened["atlas"],mesh=reopened["dependencies"]["survey_visual.usdc"],
                rig=reopened["rig_sha256"],physics=reopened["physics"],motion=reopened["motion"],
                trajectory=reopened["trajectory"],world=reopened["world"]))
        else:
            spec = read(run/"train"/g/"training_spec.json")
            fit = read(run/"train"/g/"receipt.json")
            witness = read(run/"witness"/g/"receipt.json")
            end = fit["segments"][-1]
            survey = run/"build"/g/"survey"
            cache = read(run/"seed"/g/"cache/receipt.json")
            if (spec["inputs"]["raw_manifest_sha256"] != sha(survey/"raw_inputs.sha256")
                    or spec["inputs"]["source_cameras_sha256"] != sha(survey/"survey.npz")
                    or any(cache["raw_inputs_sha256"][str(i)] != f["sha256"] for i,f in enumerate(picks))
                    or witness["status"] != "PASS" or
                    witness["checkpoint_sha256"] != fit["checkpoint_sha256"] or
                    fit["export_sha256"] != witness["export_sha256"] or
                    end["total_visits"] != 50000 or fit["iteration"] != 50000):
                raise ValueError("Unexpected training source or incomplete Gaussian readback")
            tables["gaussians"].append(dict(run=run.name,asset=tag,input_sha256=sha(raw),
                raw_manifest_sha256=spec["inputs"]["raw_manifest_sha256"],
                seed=spec["inputs"]["initializer_sha256"],checkpoint=fit["checkpoint_sha256"],
                ply=fit["export_sha256"]["gaussians.ply"],resolution="640x480",steps=fit["iteration"],
                sh=fit["active_sh_degree"],gaussians=fit["gaussian_count"],min_visits=end["visits_min"],
                max_visits=end["visits_max"],train_s=end["train_seconds"],render_check=witness["verify_mode"],
                model_readback=sha(run/"witness"/g/"receipt.json")))
        if tag == "A_G36":
            continue
        replay = read(run/"observe/dev"/tag/"motion/manifest.json")
        if replay["requests_sha256"] != rig["motion_sha256"] or len(replay["frames"]) != 9:
            raise ValueError("Protected motion request mismatch")
        for item in replay["frames"]:
            tables["motion"].append(dict(run=run.name,asset=tag,backend=replay["backend"],
                motion=rig["motion_sha256"],id=item["id"],status=item["status"],valid=item.get("valid"),
                rgb=item.get("rgb_sha256"),z=item.get("z_sha256"),alpha=item.get("alpha_sha256")))


def measure(run, split, tags, tables):
    for tag in tags:
        score = run/"score"/split/tag
        manifest = read(run/"observe"/split/tag/split/"manifest.json")
        facts = read(score/"audit.json")
        measured = rows(score/"frames.csv")
        if (facts["request"] != sha(run/"lists"/(split+".json")) or facts["request"] != manifest["requests_sha256"]
                or facts["parents"][tag] != sha(run/"observe"/split/tag/split/"manifest.json")
                or facts["target"] != sha(run/"capture"/split/"data/manifest.json")
                or len(manifest["frames"]) != len(measured)):
            raise ValueError("The score does not refer to this sensor and observation")
        for item,frame in zip(manifest["frames"],measured,strict=True):
            if (item["id"] != frame["id"] or tag != frame["asset"] or item["status"] != frame["status"]
                    or item.get("z_sha256","") != frame["z_sha256"]):
                raise ValueError("Different frame in score")
            tables["frames"].append(dict(**frame,rgb_sha256=item.get("rgb_sha256"),
                alpha_sha256=item.get("alpha_sha256"),mean_alpha=item.get("mean_alpha")))
        tables["bands"].extend(rows(score/"bands.csv"))
        if split == "confirm" and tag in RERENDER:
            again = read(run/"reload"/split/tag/split/"manifest.json")
            if any(again[k] != manifest[k] for k in ("model","requests_sha256","backend","z_definition")):
                raise ValueError("Independent observation used different assets")
            fresh = rows(run/"rescore"/split/tag/"frames.csv")
            for orig,rep,a,b in zip(manifest["frames"],again["frames"],measured,fresh,strict=True):
                if a["id"] != b["id"] or a["target_sha256"] != b["target_sha256"]:
                    raise ValueError("Independent re-evaluation changed camera or truth")
                tables["rescore"].append(dict(**b,identical=a==b,
                    rgb_identical=orig.get("rgb_sha256")==rep.get("rgb_sha256"),
                    z_identical=orig.get("z_sha256")==rep.get("z_sha256"),
                    alpha_identical=(orig["alpha_sha256"] == rep["alpha_sha256"] if tag.startswith("C_") else None)))
    if split != "explore":
        export_tasks(run,split,(*tags,*EXTRA),tables)
        for row in rows(run/"eligibility"/split/"distances.csv"):
            tables["distances"].append(dict(run=run.name,split=split,**row))


def export(run, out, stage):
    out.mkdir(parents=True,exist_ok=False)
    tables = defaultdict(list)
    tags = REQUIRED if stage == "mesh" else MODELS
    full = stage == "complete"
    builds(run,(*tags,"A_G36") if full else tags,tables)
    measure(run,"dev",tags,tables)
    if full:
        measure(run,"confirm",tags,tables)
        measure(run,"explore",("A_M36","A_G36"),tables)
        provenance(run,out,tables)
    for key,data in tables.items():
        csv_write(out/(key+".csv"),data)
    write(out/"inventory.json",dict(root=str(run),stage=stage,rows={k:len(v) for k,v in tables.items()},
                                   tables=files(out)))
    print(out, {key:len(value) for key,value in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--stage",choices=("mesh","gaussian","complete"),default="complete")
    args = parser.parse_args()
    export(args.run.resolve(strict=True),args.out,args.stage)
