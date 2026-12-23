"""Post-lock low-view checks. Keep the ICL reference inside an evaluation process."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

from scripts.phase12.runner import lock
from scripts.phase12.runtime import REPO, environment, gpu, now, read, revision, sandbox, sha, storage, write


def icl(root, wheel, out):
    import numpy as np
    from .mesh import triangles, raycast, rays
    from .physical.reference import read_reference, calibrate

    run = root/"icl/run_001"
    ref = root/"icl/reference_001/raw/living-room.obj"
    world, faces, identity = read_reference(ref, run/"survey/world.json",
                                             REPO/"study/phase13/physical/icl_obj_basis.json")
    if identity["obj_sha256"] != "510a92993ee7c87bbfe829334a0655860768b6a609439b55e2588f71aa75d968":
        raise ValueError("Reference changed")
    calibration = calibrate(world, faces, run)
    if calibration["status"] != "PASS":
        raise ValueError("Cannot score an unverified reference")
    scene = triangles(world, faces)
    rows = read(wheel/"icl/record.json")["camera"]["samples"]
    report = []
    for r, spec in zip(rows, read(wheel/"icl/requests.json")["frames"], strict=True):
        file = wheel/"icl"/(r["id"]+".npz")
        if r["id"] != spec["id"] or sha(file) != r["depth_sha256"]:
            raise ValueError("Wheel sensor output mismatch")
        with np.load(file, allow_pickle=False) as data:
            pred, mask = data["z"], data["valid"]
        _, z, valid = raycast(scene, np.array(spec["c2w"]), rays(640, 480, np.array(spec["K"])))
        common = valid & mask
        error = abs(pred[common]-z[common])
        if not error.size:
            raise ValueError("No comparable returns")
        path = out/(r["id"]+".npz")
        np.savez(path, z=z, valid=valid, common=common)
        # An independent surface can tell a missing return from geometric open space.
        close = valid & (z <= 1)
        report.append(dict(id=r["id"], pixels=z.size, reference=int(valid.sum()), measured=int(mask.sum()),
                           paired=int(common.sum()), missing=int((valid & ~mask).sum()),
                           near_ref_le_1m=int(close.sum()), near_missing=int((close & ~mask).sum()),
                           z_p50_mm=float(np.median(error))*1000, z_p90_mm=float(np.quantile(error, .9))*1000,
                           z_mae_mm=float(error.mean(dtype="f8"))*1000, z_abs_gt_20cm=int((error>.20).sum()),
                           reference_depth_sha256=sha(path)))
    write(out/"reference.json", dict(identity=identity, calibration=calibration, samples=report))
    print("ICL geometric reference", sum(r["paired"] for r in report), sum(r["reference"] for r in report))


def render(root, wheel, out):
    start = monotonic()
    out.mkdir(parents=True)
    meta = dict(pid=os.getpid(), started=now(), code=revision(), jobs=[], source=str(wheel),
                script_sha256=sha(Path(__file__)))
    for scene in ("fr3", "icl"):
        d = read(wheel/scene/"record.json")
        if d["status"] != "PASS" or d["camera"]["cameras_sha256"] != sha(wheel/scene/"requests.json"):
            raise ValueError(f"Unverified pose list: {scene}")
    for arm in ("B", "C", "reference"):
        CUDA = arm == "C"
        scene = "icl" if arm == "reference" else "fr3"
        run = root/scene/"run_001"
        d = read(run/"run.json")
        cfg = d["config"]
        raw = Path(d["raw"])
        target = out/scene
        target.mkdir(exist_ok=True)
        cmd = sandbox(cfg, target, raw)
        if cmd[-3:] != ["--chdir", str(REPO), "--"]:
            raise ValueError("Unexpected wrapper")
        env = environment(cfg, target, CUDA)
        env["PXR_WORK_THREAD_LIMIT"] = "3"
        binds = [run, wheel/scene]
        if scene == "icl":
            bindings = root/"physical/run_001/site"
            binds.extend([root/"icl/reference_001/raw", bindings])
            env["PYTHONPATH"] = str(bindings) + os.pathsep + env["PYTHONPATH"]
            worker = [cfg["cpu_python"], "-B", "-m", "scripts.phase13.low_views", "--root", str(root),
                      "--out", str(target), "--wheel", str(wheel), "--reference-only"]
        else:
            if arm == "B":
                (target/"onboard").mkdir()
                shutil.copyfile(wheel/scene/"requests.json", target/"onboard/pilot.json")
                for folder in ("B", "survey", "train"):
                    (target/folder).symlink_to(run/folder, target_is_directory=True)
            worker = [cfg["native_python" if CUDA else "cpu_python"], "-B", "-m", "scripts.phase13.observe",
                      arm, "pilot", "--run", str(target), "--raw", str(raw)]
        cmd = cmd[:-3]+[x for p in binds for x in ("--ro-bind", str(p), str(p))]+cmd[-3:]+worker
        job = dict(arm=arm, cmd=cmd, disk_gib=storage(cfg, out), started=now())
        meta["jobs"].append(job)
        if CUDA:
            job["gpu_before"] = gpu()
            if job["gpu_before"]["free_mib"] < cfg["min_gpu_free_mib"]:
                raise RuntimeError("Insufficient GPU memory")
            shutil.copytree(Path(cfg["extensions"]), target/".cache/extensions")
        tic = monotonic()
        log = out/(arm+".log")
        with log.open("x") as stream:
            process = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            job.update(pid=process.pid)
            write(out/"jobs.json", meta)
            rc = process.wait()
        job.update(exit_code=rc, seconds=monotonic()-tic, log_sha256=sha(log))
        write(out/"jobs.json", meta)
        print(log.read_text()[-950:])
        if rc:
            raise SystemExit(rc)
    meta.update(ended=now(), seconds=monotonic()-start)
    write(out/"jobs.json", meta)


def summarize(wheel, out):
    import numpy as np
    from PIL import Image, ImageDraw
    from .film import BG, COLORS, INK, MUTE, text
    from .figures import depth_map

    plan = wheel/"fr3/requests.json"
    requests = read(plan)["frames"]
    a = read(wheel/"fr3/record.json")["camera"]["samples"]
    b, c = [read(out/f"fr3/pilot_{arm}/render_manifest.json") for arm in "BC"]
    records = []
    if not b["requests_sha256"] == c["requests_sha256"] == sha(plan):
        raise ValueError("Camera digest mismatch")
    for s, x, y, z in zip(requests, a, b["frames"], c["frames"], strict=True):
        if any(s[key] != y[key] or s[key] != z[key] for key in s) or x["id"] != s["id"]:
            raise ValueError("Differing viewpoints")
        fname = x["id"]+".npz"
        with np.load(wheel/"fr3"/fname) as p, np.load(out/"fr3/pilot_B"/y["depth"]) as q, \
                np.load(out/"fr3/pilot_C"/z["depth"]) as h:
            np.testing.assert_array_equal(p["z"], q["z"])
            both = p["valid"] & h["valid"]
            diff = abs(p["z"][both]-h["z"][both])
            records.append(dict(id=s["id"], tick=s["tick"], time_s=s["timestamp_s"], pixels=p["z"].size,
                                A=x["valid"], B=y["valid"], C=z["valid"], paired_AC=int(both.sum()),
                                AC_abs_z_difference_p50_m=float(np.median(diff)), AC_abs_gt_20cm=int((diff>.2).sum()),
                                C_median_z_m=float(np.median(h["z"][h["valid"]])),
                                A_median_z_m=float(np.median(p["z"][p["valid"]])),
                                C_valid_under_0_5m=int((h["valid"] & (h["z"]<.5)).sum()),
                                A_hash=x["sha256"], B_hash=y["sha256"], C_hash=z["sha256"]))
    ref = read(out/"icl/reference.json")
    brief = dict(fr3=records, icl=ref["samples"], obj_sha256=ref["identity"]["obj_sha256"],
                 reference_sha256=sha(out/"icl/reference.json"), source_cameras_sha256=sha(plan),
                 fr3_render={a: d["stats"] for a, d in zip("BC", (b, c))})
    image = Image.new("RGB", (1664, 1178), BG)
    draw = ImageDraw.Draw(image)
    text(draw, (32, 25), "两条自动路线都到达了终点，车载相机能看到多少？", 37, INK, True)
    text(draw, (33, 88), "原保护逻辑下的 CPU PhysX 轮驱  ·  每条路线均布抽 9 帧  ·  下图各取第 5 帧  ·  640 × 480  离线观测", 22, MUTE)
    s = records[4]
    r = ref["samples"][4]
    fn = s["id"]+".png"
    paths = [wheel/"fr3"/fn, out/"fr3/pilot_B/frames"/fn, out/"fr3/pilot_C/frames"/fn]
    panels = [Image.open(p) for p in paths]
    panels.append(Image.open(wheel/"icl"/(r["id"]+".png")))
    for directory in (wheel/"icl", out/"icl"):
        with np.load(directory/(r["id"]+".npz")) as data:
            panels.append(depth_map(data["z"], data["valid"]))
    captions = [f"fr3   {s['id']}    /    {arm}   有效 {100*s[arm]/s['pixels']:.1f}%" for arm in "ABC"]
    captions.extend([f"ICL   {r['id']}    /    A   有效 {100*r['measured']/r['pixels']:.1f}%",
                     "A   视觉网格首交深度", "独立 OBJ 首交深度"])
    for i, panel in enumerate(panels):
        x, y = 32+(i % 3)*540, 148+(i//3)*450
        text(draw, (x, y), captions[i], 24, COLORS[i%3], True)
        image.paste(panel.convert("RGB").resize((520, 390), Image.Resampling.LANCZOS), (x, y+44))
    text(draw, (32, 1065), "上排无同位实拍。下排深度颜色从近处黄色到远处蓝色，0.1–1 m，超过 1 m 饱和。黑色深度代表未击中。", 22, INK)
    text(draw, (32, 1122), "实测 RGB-D 重建    TUM RGB-D Benchmark  /  Sturm 等  /  CC BY 4.0       合成场景    ICL-NUIM  /  Handa 等  /  CC BY 3.0", 20, MUTE)
    image.save(out/"onboard_new.jpg", quality=92, subsampling=0)
    write(out/"summary.json", dict(brief, figure_sha256=sha(out/"onboard_new.jpg")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "wheel", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--reference-only", action="store_true")
    args = p.parse_args()
    w, inputs, target = args.root.resolve(), args.wheel.resolve(), args.out.resolve()
    if args.reference_only:
        icl(w, inputs, target)
    else:
        with lock(w.parent/".phase12-gpu0.lock"):
            render(w, inputs, target)
        summarize(inputs, target)
