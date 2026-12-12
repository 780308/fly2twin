"""Create a portable Phase X bundle after training, camera lock and film verification."""
import argparse
import shutil
from pathlib import Path

from scripts.phase10.training.inputs import REPO, RUN, TRAINING, read
from .assemble import assemble, copy, dump, manifest, sha
from .visuals import curves, evidence
from .transfer import join

D = RUN / "display"
F = RUN / "film/formal"
E = RUN / "evidence"
A = RUN / "audit"
H = TRAINING / "H2-seed42"
ARMS = ["M-GS-old", "M-GS-new", "M-RGB"]


def pair(step):
    label = f"{step:06d}"
    score = H / ("score_" + label)
    model = H / ("model_" + label)
    return label, score, model


def create_config(step, film_arm, caption, text):
    label, score, model = pair(step)
    identity = read(model / "identity.json")
    ckpt = Path(identity["checkpoint"])
    if sha(ckpt) != identity["checkpoint_sha256"]:
        raise ValueError("Training checkpoint identity mismatch")
    asset = model / "export/gaussians.ply"
    decision = read(A / "decision_lock.json")
    if sha(asset) != decision["models"][decision["selected_model"]]["sha256"]:
        raise ValueError("Model differs from the locked PLY")
    if sha(asset) != read(D / "M-GS-new.json")["model_sha256"]:
        raise ValueError("Appearance was baked using another PLY")
    if film_arm != read(F / "film_metrics.json")["film_arm"]:
        raise ValueError("Take selection differs from verification")
    active = F / "takes" / film_arm
    verified = F / "verified" / film_arm
    movie = verified / "media"
    vis = read(score / "evaluation.json")["equal_weight_joint"]
    native = read(F / "native_metrics/appearance.json")
    rows = []
    for name, label_cn in (("R0", "旧 T3 · 直接渲染"), ("H2", f"H2 {step//1000}k · 直接渲染")):
        m = vis["metrics"][name]
        rows.append([label_cn, vis["frames"], f"{m['psnr_db']:.3f} dB", f"{m['lpips_alex']:.4f}",
                     f"{m['common_z_p50_m']*100:.2f} cm"])
    for arm in ARMS:
        m = native["arms"][arm]["known_dev_full"]
        rows.append([f"Isaac · {arm}", m["n"], f"{m['psnr_db']:.3f} dB", f"{m['lpips_alex']:.4f}", "—"])
    join(score, E)
    files = {
        "matched_cameras.json":E/"matched_cameras.json", "matched_cameras.csv":E/"matched_cameras.csv",
        "native_per_view.csv":F/"native_metrics/per_view_roi.csv",
        "transition_detail.webp":F/"comparison/transition_detail.webp",
        "both_models.webp":F/"comparison/same_view_detail.webp",
        "static_environment_temporal.csv":verified/"audit/static_environment_temporal.csv",
        "visual_metrics.csv":score/"per_frame.csv", "visual_blocks.csv":score/"summary.csv",
        "visual_gate.json":score/"evaluation.json", "visual_roi.csv":score/"roi.csv",
        "training_config.json":H/"config.json", "optimizer_state.json":model/"identity.json",
        "dev_scores.csv":TRAINING/"summary/dev_scores.csv", "restore.json":TRAINING/"replay_warm/verify.json",
        "camera_split.json":A/"split.json", "diagnostics.json":A/"diagnostics.json",
        "decision_lock.json":A/"decision_lock.json", "blind_cameras.csv":A/"blind/frames.csv",
        "surface.csv":E/f"surface_{label}.csv", "surface.json":E/f"surface_{label}.json",
        "particle_fields.json":E/"particle_fields.json", "uv_layout.json":D/"atlas_final/layout.json",
        "old_texture.json":D/"M-GS-old.json", "new_texture.json":D/"M-GS-new.json",
        "film_metrics.json":F/"film_metrics.json", "appearance.json":F/"native_metrics/appearance.json",
        "native_poster.webp":movie/"travel.webp", "video.json":movie/"media_receipt.json",
        "physics_metrics.json":active/"physics_validation.json",
        "take.json":verified/"audit/take_audit.json", "capture_receipt.json":active/"capture_receipt.json"
    }
    checks = TRAINING / "verification" / label
    files.update({
        "blind_scores.json":A/"blind_scores.json", "formal_usd.json":A/"formal_usd_arms_reopen.json",
        "texture_lineage.json":A/"formal_atlas_lineage.json", "ply_readback.json":checks/"ply_readback.json",
        "ply_dev.json":checks/"ply_score/evaluation.json", "training_views.json":checks/"train_diagnostics/diagnostics.json",
        "training_curve.json":H/"curve.json", "topology.json":H/"topology.json",
        "training_seed.json":TRAINING/"independent_init/H2.json", "training_inputs.json":TRAINING/"input_cache/receipt.json",
        "training_cameras.csv":A/"train.csv", "known_legacy.csv":A/"legacy.csv", "known_extra.csv":A/"extra.csv",
        "surface_roi.json":A/f"H2-{label}_roi_readback.json", "ply_reopen.json":A/f"H2-{label}_ply_reopen.json",
        "comparison.json":F/"comparison/media_receipt.json",
        "native_configuration.json":active/"film_config.json", "isaac5_id.txt":active/"isaac_image_id.txt",
        "script_hashes.txt":active/"code.sha256", "native_development.json":active/"development_capture.json",
        "pilot.json":A/"H1-native-pilot_full_decode.json", "resource_usage.json":E/"resource_usage.json"
    })
    files["texture_edges.json"] = E / "texture_edges.json"
    files["audit/core_tests.log"] = RUN/"coordinator/final_core.log"
    files["export_scene.json"] = model / "export/scene.json"
    files["recording_preview.json"] = F / "preview_verified/media/media_receipt.json"
    files["audit/reproduce_checks.sh"] = REPO / "scripts/phase10/audit/verify_native.sh"
    for check in sorted((A / "formal_native").glob("*.json")):
        files["audit/" + check.name] = check
    browser = A / "formal_native/browser_verified"
    if (browser / "receipt.json").is_file():
        for name in ("receipt.json", "view_0_full_ply.png", "view_0_pointcloud.png"):
            files["audit/browser_verified/" + name] = browser / name
    for name in ("cost", "gaussian_stats_final", "gpu_training_time", "h2_convergence",
                 "selected_model", "ply_cpu_readback"):
        files[name + ".json"] = TRAINING/"summary"/(name + ".json")
    other = TRAINING / "H2-seed43"
    repeated = other / ("score_" + label) / "evaluation.json"
    if repeated.is_file():
        files["repeat_seed43.json"] = repeated
        files["repeat_seed43_convergence.json"] = TRAINING/"summary/h2_seed43_convergence.json"
        files["repeat_seed43_config.json"] = other / "config.json"
        files["repeat_seed43_frames.csv"] = repeated.with_name("per_frame.csv")
        recheck = RUN/"coordinator/seed_pair_recheck/verified.json"
        if recheck.is_file():
            files["repeat/verified.json"] = recheck
        comparison = TRAINING/"paired"/("H2-seed43-vs-seed42-" + label)
        for item in ("evaluation.json", "paired.csv", "per_frame.csv", "roi.csv", "summary.csv"):
            files["repeat/" + item] = comparison/item
    for photo in sorted((F/"native_metrics").glob("*_comparison.webp")):
        files[photo.name] = photo
    for arm, step_num in (("H1",30000), ("H2",30000), ("H2",10000), ("D1",10000), ("R1",2000)):
        folder = TRAINING/f"{arm}-seed42"/f"score_{step_num:06d}"
        for item in ("evaluation.json", "roi.csv", "per_frame.csv", "summary.csv"):
            files[f"controls/{arm}_{step_num}_{item}"] = folder/item
    for name in ("029","056","070","078"):
        assert f"extra_{name}_comparison.webp" in files
    for arm in ARMS:
        files[f"{arm}_audit.json"] = F/"verified"/arm/"audit/take_audit.json"
        files[f"{arm}_media.json"] = F/"verified"/arm/"media/media_receipt.json"
    extra = [ckpt, model/"export/gaussians.ply", model/"identity.json",
             TRAINING/"independent_init/H2.npz",D/"atlas_final/layout.npz",D/"M-GS-new-cloud.ply",
             A/"blind/survey.npz",TRAINING/"input_cache/receipt.json",model/"train/final.pt",
             A/"locked_blind_R0/render_receipt.json", A/"locked_blind_H2-50k/render_receipt.json"]
    if repeated.is_file():
        extra.append(other / ("checkpoint_" + label + ".pt"))
    for arm in ARMS:
        take = F / "takes" / arm
        extra.extend(take / name for name in ("trajectory_tum_patrol.csv","contacts_tum_patrol.csv",
                  "rigid_link_poses.jsonl","native_frames.jsonl","capture_receipt.json","physics_validation.json"))
        files[f"{arm}_frames.jsonl"] = take / "native_frames.jsonl"
        files[f"{arm}_visibility.csv"] = F/"verified"/arm/"audit/frame_visibility.csv"
        extra.extend([D/arm/"scene.usda",D/arm/"appearance.png",F/"verified"/arm/"media/native_clean.mp4"])
    keys = [("R1",2000,"短训，仅提高输入分辨率。"),
            ("H1",30000,"同一初始化，充分训练 30,000 步。"),
            ("H2",30000,"与 H1 同步数，初始点增加至 60,000。"),
            ("H2",10000,"与 D1 同步数，保留绝对米制深度损失。"),
            ("D1",10000,"与 H2 同步数，仅关闭绝对深度项，保留相关性损失。")]
    cards = [dict(id=f"{name}_{n}",name=f"{name} · {n//1000}k",detail=detail,
                  renders=str(TRAINING/f"{name}-seed42/dev_{n:06d}")) for name,n,detail in keys]
    config = dict(arm="H2", seed=42, step=step, init_count=60000, selected_model=decision["selected_model"],
                  export=str(model/"export"), checkpoint=str(ckpt), surface_cloud=str(D/"M-GS-new-cloud.ply"),
                  paired_stages={arm:str(D/arm/"scene.usda") for arm in ARMS if arm != film_arm},
                  stage=str(D/film_arm/"scene.usda"), film_arm=film_arm, take=str(active.resolve()),
                  film_caption=caption,short_conclusion=text,fixed_arms=cards,rows=rows,
                  media_files={"tum_patrol_gs_old.mp4":str(F/"verified/M-GS-old/media/native_clean.mp4"),
                               "tum_patrol_gs_new.mp4":str(F/"verified/M-GS-new/media/native_clean.mp4"),
                               "tum_patrol_best_native.mp4":str(movie/"native_clean.mp4"),
                               "tum_patrol_before_after.mp4":str(F/"comparison/native_old_new.mp4"),
                               "tum_patrol_technical.mp4":str(movie/"native_technical.mp4")},
                  evidence_files={name:str(path) for name,path in files.items()},
                  external_artifacts=[str(x.resolve()) for x in extra])
    for path in list(config["media_files"].values())+list(config["evidence_files"].values())+config["external_artifacts"]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    target = E/"selected_config.json"
    dump(target, config)
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", type=int)
    p.add_argument("film_arm",choices=ARMS)
    p.add_argument("caption")
    p.add_argument("conclusion")
    p.add_argument("--output",type=Path,default=RUN/"phase10_delivery")
    p.add_argument("--refresh-evidence", action="store_true",
                   help="Update late checks without rewriting verified models, scenes or videos")
    args=p.parse_args()
    config=create_config(args.step,args.film_arm,args.caption,args.conclusion)
    if args.refresh_evidence:
        dest = args.output
        selected = read(config)
        previous = read(dest/"evidence/selected_config.json")
        for key in ("stage", "film_arm", "film_caption", "take", "short_conclusion", "rows", "export", "fixed_arms"):
            if selected[key] != previous[key]:
                raise ValueError(f"Another release is present: {key}")
        verified = read(A/"formal_native/delivery_media_full_decode.json")
        for filename, receipt in verified.items():
            if sha(dest/"media"/filename) != receipt["sha256"]:
                raise ValueError(f"Verified media changed: {filename}")
        for name, path in selected["evidence_files"].items():
            copy(path, dest/"evidence"/name)
        for src in (REPO/"scripts/phase10/reproduce").iterdir():
            if src.is_file():
                shutil.copy2(src, dest/"reproduce"/src.name)
        copy(config, dest/"evidence/selected_config.json")
    else:
        assemble(config,args.output)
        evidence(H/f"dev_{args.step:06d}",args.output)
    curves(args.output)
    copy(REPO/"study/phase10/README.md",args.output/"README.md")
    manifest(args.output,config)


if __name__=="__main__":
    main()
