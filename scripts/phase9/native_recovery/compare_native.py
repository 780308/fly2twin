"""Compare two native engineering films to the same unwarped training photographs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def projected_masks(survey, surface, shots):
    import open3d as o3d
    from scripts.phase9.visual.input_data import backproject
    mesh = o3d.io.read_triangle_mesh(str(survey/"registered_rgbd_tsdf.ply"))
    tri = np.asarray(mesh.triangles)
    rgb = np.asarray(mesh.vertex_colors)
    original = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4).astype("f4")
    with np.load(surface) as baked:
        painted = np.any(abs(baked["linear"]-original) > 1e-6,axis=1)
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    masks = {}
    for shot in json.loads(shots.read_text())["shots"]:
        w,h=shot["capture_resolution"]
        pose=np.asarray(shot["pose_camera_to_world_optical"])
        directions=backproject(w,h,np.asarray(shot["intrinsic"])) @ pose[:3,:3].T
        origins=np.broadcast_to(pose[:3,3],directions.shape)
        hits=scene.cast_rays(o3d.core.Tensor(np.concatenate([origins,directions],axis=-1).astype("f4")),nthreads=2)
        ok=np.isfinite(hits["t_hit"].numpy())
        mask=np.zeros_like(ok)
        mask[ok]=painted[tri[hits["primitive_ids"].numpy()[ok]]].any(axis=1)
        masks[shot["survey_frame"]]=mask
    return masks


def compare(reference, candidate, survey, raw, surface, shots, output):
    output.mkdir()
    frames = list(csv.DictReader((survey/"frames.csv").open()))
    ledger = [[json.loads(line) for line in (arm/"native_frames.jsonl").open()] for arm in (reference,candidate)]
    if len(ledger[0]) != len(ledger[1]):
        raise ValueError("Incompatible native film lengths")
    references = {}
    masks = projected_masks(survey,surface,shots)
    previous_t0 = None
    rows, witness = [], []
    for a, b in zip(*ledger):
        camera = a["render"]["survey_frame"]
        if camera != b["render"]["survey_frame"] or a["tick"] != b["tick"]:
            raise ValueError("Unpaired native camera or solver tick")
        if camera not in references:
            if frames[camera]["training"] != "True":
                raise ValueError("Expected a train-side camera")
            references[camera] = np.asarray(Image.open(raw/frames[camera]["rgb"]).convert("RGB")).astype("f4")
        gt = references[camera]
        images = [np.asarray(Image.open(root/f["render"]["file"]).convert("RGB")).astype("f4")
                  for root,f in zip((reference,candidate),(a,b))]
        score = [-10*np.log10(np.mean((pixels-gt)**2)/255**2) for pixels in images]
        diff = np.max(abs(images[0]-images[1]),axis=2)
        row = dict(index=a["index"],tick=a["tick"],camera=camera,t0_db=float(score[0]),surface_db=float(score[1]),
                   pixel_change_over_12_fraction=float((diff>12).mean()))
        mask=masks[camera]
        for side,region in (("projected",mask),("outside",~mask)):
            row[side+"_pixels"]=int(region.sum())
            row[side+"_changed12"]=float((diff[region]>12).mean())
            row[side+"_mae8"]=float(np.abs(images[0][region]-images[1][region]).mean())
        row["t0_consecutive_hold_changed12"]=""
        if a["phase"] in ("settle","brake") and previous_t0 is not None and previous_t0[0]==camera:
            row["t0_consecutive_hold_changed12"]=float((np.abs(images[0]-previous_t0[1]).max(axis=2)>12).mean())
        previous_t0=(camera,images[0])
        rows.append(row)
        if a["index"] in (0, len(ledger[0])//2):
            witness.append([Image.fromarray(im.astype("u1")).resize((400,300)) for im in (gt,*images)])
    with (output/"per_frame.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    stats = {}
    for camera in references:
        group=[r for r in rows if r["camera"]==camera]
        stats[str(camera)]={k:float(np.mean([r[k] for r in group])) for k in ("t0_db","surface_db","pixel_change_over_12_fraction","projected_pixels","projected_changed12","outside_changed12","projected_mae8","outside_mae8")}
        stats[str(camera)]["frames"]=len(group)
        hold=[r["t0_consecutive_hold_changed12"] for r in group if r["t0_consecutive_hold_changed12"] != ""]
        stats[str(camera)]["t0_hold_change_fraction_median"]=float(np.median(hold)) if hold else None
    sheet = Image.new("RGB",(1200,632),"#eff5f3")
    d=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",17)
    for col,title in enumerate(("原始训练照片","Isaac Sim 5 · T0 实测表面","Isaac Sim 5 · T3 局部表面着色")):
        d.text((400*col+10,3),title,font=font,fill="#153128")
    for i,group in enumerate(witness):
        for j,im in enumerate(group): sheet.paste(im,(j*400,i*300+32))
    sheet.save(output/"native_comparison.webp",quality=90)
    (output/"appearance.json").write_text(json.dumps({"frames":len(rows),"fixed_camera":True,
        "scope":"Every native full RGB pixel, including live CAD and unmodelled/occluded pixels; these two surveyed training views are correlated.",
        "output":"No spatial or photometric alignment; per-frame RGB PSNR against the original training camera.",
        "camera_means":stats},indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("reference","candidate","survey","raw","surface","shots","output"): p.add_argument(k,type=Path)
    compare(**vars(p.parse_args()))
