"""CPU replay of native films, comparing equal optical rays and same-tick native imagery."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scripts.phase10.audit.recompute_visibility import camera_from_capture, cad_depth
from scripts.phase10.film.geometry import MeasuredRoom
from scripts.phase9.visual.composite_motion import cad_parts

ARMS = ("M-GS-old", "M-GS-new", "M-RGB")
SIZE = (1920, 1080)
WITNESS = (0, 4, 412, 416, 420)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_native(take, stamp):
    path = take/stamp["file"]
    if sha(path) != stamp["sha256"]:
        raise ValueError(f"Changed native exposure {path}")
    with Image.open(path) as im:
        if im.size != SIZE:
            raise ValueError("Original resolution changed")
        return np.array(im.convert("RGB"), dtype="u1")


def temporal(now, prev, keep):
    delta = np.abs(now[keep].astype("i2")-prev[keep].astype("i2"))
    return float(delta.mean()), float(np.mean(delta.max(axis=1)>12))


def dump_csv(path, values):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=values[0])
        writer.writeheader()
        writer.writerows(values)


def run(work, run_dir):
    repo = Path(__file__).resolve().parents[2]
    study = repo/"study/phase11"
    baseline = read(study/"baseline.json")
    if run_dir != (work/baseline["run"]).resolve():
        raise ValueError("Wrong run root")
    takes = {a:(work/baseline["native_arms"][a]["frame_ledger"]["path"]).parent for a in ARMS}
    audit = takes["M-RGB"].parents[3]/"audit/formal_native/M-RGB-visibility.json"
    audit_sources = read(audit)["source_sha256"]
    cad_locator = next(Path(k) for k in audit_sources if k.endswith("cad_parts.npz"))
    archive_root = Path(baseline["work_root"]).name
    cad = work.joinpath(*cad_locator.parts[cad_locator.parts.index(archive_root)+1:])
    mesh = work/baseline["surface"]["mesh"]["path"]
    layout = work/baseline["surface"]["layout"]["path"]
    outputs = [study/"pipeline_film.json",study/"pipeline_film_views.csv",study/"pipeline_film_static.csv",
               repo/"docs/pipeline/diagrams/native_timing.webp"]
    print(f"inputs={takes}, {cad}, {mesh}, {layout}; outputs={outputs}", flush=True)
    for path, expected in [(mesh,baseline["surface"]["mesh"]["sha256"]), (layout,baseline["surface"]["layout"]["sha256"]),
                           (cad,next(v for k,v in audit_sources.items() if k.endswith("cad_parts.npz")))]:
        if sha(path)!=expected:
            raise ValueError(f"Changed geometry {path}")
    ledgers = {a:[json.loads(l) for l in (take/"native_frames.jsonl").read_text().splitlines()] for a,take in takes.items()}
    ticks = list(range(0,2405,4))
    if any([r["tick"] for r in frames] != ticks for frames in ledgers.values()):
        raise ValueError("Timeline differs")
    room = MeasuredRoom(mesh, layout)
    parts = cad_parts(cad)

    @lru_cache(maxsize=2)
    def room_at(pose, camera):
        return room.view(np.asarray(pose).reshape(4,4),np.asarray(camera).reshape(3,3),*SIZE)

    marker = []
    static_pairs = []
    prior = None
    prior_camera = None
    prior_rect = None
    witness_imgs = {}
    for i,tick in enumerate(ticks):
        rows = {a:ledgers[a][i] for a in ARMS}
        ref = rows["M-RGB"]
        render = ref["render"]
        for a, record in rows.items():
            if (record["rigid_physx_xyzw"]!=ref["rigid_physx_xyzw"] or any(record["render"].get(field) != render.get(field) for field in
                    ("hydra_view_matrix","hydra_projection_matrix","render_configuration"))):
                raise ValueError(f"Source image pair is unmatched at {tick} in {a}")
        optical, K = camera_from_capture(render, *SIZE)
        key = (tuple(optical.flatten()),tuple(K.flatten()))
        room_z, hit, supported, assigned = room_at(*key)
        robot_z, crop, isolated_n = cad_depth(parts, ref["rigid_physx_xyzw"], optical, K, *SIZE)
        visible = np.isfinite(robot_z) & (robot_z<room_z[crop])
        y, x = np.nonzero(visible)
        rect = (int(x.min()+crop[1].start),int(y.min()+crop[0].start),
                int(x.max()+1+crop[1].start),int(y.max()+1+crop[0].start))
        ncad = int(visible.sum())
        env = SIZE[0]*SIZE[1]-ncad
        room_n, support_n, assigned_n = [int(mask.sum()-(mask[crop]&visible).sum()) for mask in (hit,supported,assigned)]
        if not (0 <= assigned_n <= support_n <= room_n <= env):
            raise ValueError(f"Face support masks do not nest at {tick}")
        sampled = {a:load_native(takes[a],rows[a]["render"]) for a in ARMS}
        if tick in WITNESS:
            for a in ARMS:
                witness_imgs[tick,a] = Image.fromarray(sampled[a]).resize((480,270),Image.Resampling.LANCZOS)
        sampled = {a:p[::4,::4].copy() for a,p in sampled.items()}
        # Temporal masks use both silhouettes; matched-arm masks use current actual visible CAD.
        keep = (supported[::4,::4]&assigned[::4,::4]).copy()
        whole_env = np.ones_like(hit)
        whole_env[crop] &= ~visible
        paired_mask = whole_env[::4,::4]
        row = dict(tick=tick,shot=render["shot"],fixed_camera_from_prev=bool(key==prior_camera),
                   focal_mm=render["focal_mm"],isolated_cad_px=isolated_n,visible_cad_px=ncad,environment_px=env,
                   no_TSDF_hit_px=env-room_n,hit_without_training_support_px=room_n-support_n,
                   supported_without_atlas_px=support_n-assigned_n,assigned_px=assigned_n,
                   paired_grid_environment_n=int(paired_mask.sum()))
        for a,b,name in [(ARMS[0],ARMS[1],"old_new"),(ARMS[1],ARMS[2],"new_rgb")]:
            mae,frac = temporal(sampled[a], sampled[b], paired_mask)
            row[name+"_same_tick_mae8"]=mae
            row[name+"_same_tick_fraction_over12"]=frac
        marker.append(row)
        if prior_camera == key:
            for left,top,right,bottom in (prior_rect, rect):
                keep[max(0,top-32)//4:(min(SIZE[1],bottom+32)+3)//4,
                     max(0,left-32)//4:(min(SIZE[0],right+32)+3)//4] = False
            pair = dict(first=tick-4,last=tick,n=int(keep.sum()))
            for a in ARMS:
                pair[a+"_mae8"],pair[a+"_fraction_over12"] = temporal(sampled[a],prior[a],keep)
            static_pairs.append(pair)
        prior,prior_camera,prior_rect = sampled,key,rect
        if i%100==0:
            print("Checked frame",i,"of",len(ticks),flush=True)
    # Fixed ordering and common full-frame resize. Every row displays the exact same native tick.
    board=Image.new("RGB",(3*480,5*298+44),"#122333")
    pen=ImageDraw.Draw(board)
    for col,a in enumerate(ARMS):
        pen.text((480*col+16,12),a,fill="white",font_size=21)
    for r,t in enumerate(WITNESS):
        pen.text((10,44+r*298),f"Physics tick {t}   |   {t/120:.3f} s",fill="white",font_size=16)
        for col,a in enumerate(ARMS):
            board.paste(witness_imgs[t,a],(col*480,44+r*298+24))
    board.save(outputs[3],quality=86)
    dump_csv(outputs[1],marker)
    dump_csv(outputs[2],static_pairs)
    static = {}
    for a in ARMS:
        errors = [r[a+"_mae8"] for r in static_pairs]
        hist = {int(r["last_tick"]):r for r in csv.DictReader((takes[a].parents[1]/"verified"/a/"audit/static_environment_temporal.csv").open())}
        sample_delta=max(abs(r["n"]-int(hist[r["last"]]["sampled_px"])) for r in static_pairs)
        mae_delta=max(abs(r[a+"_mae8"]-float(hist[r["last"]]["mean_abs_rgb_delta_8bit"])) for r in static_pairs)
        static[a]=dict(mean_pair_mae8=float(np.mean(errors)),p95_pair_mae8=float(np.percentile(errors,95)),
                       worst=max(static_pairs,key=lambda r:r[a+"_mae8"]),
                       mean_pair_mae8_without_start_for_diagnosis=float(np.mean(errors[1:])),
                       comparison_to_archived_implementation={"max_pair_sample_count_delta":sample_delta,"max_pair_mae8_delta":mae_delta})
    totals={f:sum(r[f] for r in marker) for f in ("environment_px","no_TSDF_hit_px","hit_without_training_support_px","supported_without_atlas_px","assigned_px","visible_cad_px")}
    total=totals["environment_px"]
    review=read(audit)
    original = {r["tick"]:r for r in review["per_frame"]}
    check={
        "max_environment_px_delta":max(abs(r["environment_px"]-original[r["tick"]]["environment_px"]) for r in marker),
        "max_no_hit_px_delta":max(abs(r["no_TSDF_hit_px"]-(original[r["tick"]]["environment_px"]-original[r["tick"]]["room_n"])) for r in marker),
        "max_assigned_px_delta":max(abs(r["assigned_px"]-original[r["tick"]]["assigned_n"]) for r in marker)}
    result=dict(method="CPU retrace every full-resolution Hydra view through TSDF and live CAD; common identity across all three arms. Check lossless PNG hashes and read all 1806 native pictures. Static: exact adjacent optics, assigned+supported every fourth pixel each axis, both robot bounding boxes plus 32px guard excluded. Moving: same-tick inter-arm differences on all every-fourth non-robot rays including holes; no moving-camera flicker measurement.",
                inputs={"mesh":sha(mesh),"layout":sha(layout),"cad":sha(cad),"frame_ledgers":{a:sha(t/"native_frames.jsonl") for a,t in takes.items()}},
                movie_frames=602,native_resolution=SIZE,non_CAD_geometry_totals_per_arm=totals,
                fractions_over_whole_environment={f:v/total for f,v in totals.items() if f not in ("environment_px","visible_cad_px")},
                worst_no_hit_tick=max(marker,key=lambda r:r["no_TSDF_hit_px"]/r["environment_px"]),
                fraction_covered_over_supported=totals["assigned_px"]/(totals["assigned_px"]+totals["supported_without_atlas_px"]),
                static_pairs=len(static_pairs),moving_pairs=len(ticks)-1-len(static_pairs),
                static_sample_pixels=sum(r["n"] for r in static_pairs),static=static,
                focused_same_tick=[r for r in marker if r["tick"] in WITNESS],
                first_static_pair=static_pairs[0],geometry_check_to_archived_independent_review=check,
                caveat="No-hit includes out-of-survey rays and geometric holes; pixel color alone does not separate them. Supported/no assignment and hit/no training support are distinct visible surface cases. Same-tick arm differences measure an appearance difference under identical motion, not absolute quality or temporal flicker.")
    outputs[0].write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Complete",totals,len(static_pairs),check,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    run(args.work.resolve(),args.run.resolve())
