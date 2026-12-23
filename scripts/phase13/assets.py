"""Extract the current metric, per-arm, map, placement and reference-camera receipts for the reader."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import read, sha, write
from .delivery import RUNS


def summarize(w):
    results={}
    for scene,rid in RUNS.items():
        run=w/scene/rid
        paths=["survey/survey.json","survey/protocol.json","navigation/map/map_summary.json",
               "A/scene/route.json","A/readback.json","A/scene/package_receipt.json"]
        survey, protocol, grid, route, a, package = [read(run/p) for p in paths]
        result=dict(run=scene+"/"+rid, surface=survey["training_surface"], metric=survey["metric_registration_gate"],
                    floor=survey["floor"], survey={k:v for k,v in survey.items() if k.startswith(
                        ("actual_", "heldout_projective"))}, schema=protocol.get("schema","historical"),
                    map={k:grid[k] for k in ("depth_frames_used","engineering_components","engineering_state_counts",
                                              "strict_largest_center","modeled_gap_cells")},
                    route=route, physical_sha256=package["sha256"]["measured_collision.usdc"])
        results[scene]=result
        for arm in ("A",) if scene=="icl" else ("A","B"):
            if arm=="B":
                paths += ["B/readback.json","B/scene/package_receipt.json","train/model/identity.json",
                          "train/fit/config.json","gallery_C/render_manifest.json","gallery_C/frames/g000.png"]
                result["recipe"]=read(run/"train/fit/config.json")
                ident=read(run/"train/model/identity.json")
                g=read(run/"gallery_C/render_manifest.json")["frames"][0]
                if (g["id"]!="g000" or g["K"]!=a["first"]["K"] or g["c2w"]!=a["first"]["c2w"]
                        or sha(run/"gallery_C"/g["image"])!=g["sha256"]):
                    raise ValueError("First camera changed")
                result["C"]={k:g[k] for k in ("id","backend","depth_source","valid","pixels","sha256")}
                result["C"].update(export_sha256=ident["export_sha256"],iteration=ident["iteration"])
            report=read(run/arm/"readback.json")
            if report["status"]!="PASS" or any(a[k]!=report[k] for k in ("geometry","collision","layout","costmap")):
                raise ValueError("Physical or mesh alignment drift")
            row={k:report[k] for k in ("model","first","axes","engine_from_world","meters_per_unit","geometry",
                                      "material","layout","atlas","collision","robot","costmap","vertices","faces")}
            row["sources_count"]=len(report["sources"])
            row["sources_train_ids"]=[r["frame"] for r in report["sources"]]
            row["first_png_sha256"]=sha(run/arm/"first.png")
            row["first_depth_sha256"]=sha(run/arm/"first_z_m.npy")
            result[arm]=row
        result["receipts"]={p:sha(run/p) for p in paths}
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    data=summarize(args.root.resolve())
    write(args.out,data)
    for k,v in data.items():
        print(k,v["run"],v["metric"],v["map"]["engineering_state_counts"],v["physical_sha256"])
