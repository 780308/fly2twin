"""Copy a portable subset of the measured Phase X evidence into the report tree."""
from pathlib import Path

from scripts.phase10.training.inputs import REPO, RUN, read
from .assemble import sha, copy, dump


def main():
    bundle = RUN / "phase10_delivery"
    evidence = bundle / "evidence"
    report = REPO / "study/phase10"
    archive = RUN / "fly2twin_phase10_offline.zip"
    release = read(evidence / "artifact_manifest.json")
    full = {item['path']: item for item in release["files"]}
    if sha(bundle/"README.md") != sha(report/"README.md"):
        raise ValueError("Report and archive must match")
    for name in (
        "dev_scores.csv", "convergence.png", "visual_gate.json", "training_config.json",
        "repeat_seed43.json", "repeat_seed43_config.json", "blind_scores.json", "decision_lock.json",
        "surface.json", "resource_usage.json", "texture_edges.json", "matched_cameras.csv",
        "matched_cameras.json", "physics_metrics.json", "film_metrics.json", "particle_fields.json",
        "audit/independent_review.json", "audit/delivery_media_full_decode.json",
        "detail_029.webp", "extra_056_comparison.webp", "transition_detail.webp", "extra_078_comparison.webp",
    ):
        source = evidence / name
        if sha(source) != full['evidence/' + name]['sha256']:
            raise ValueError(f'Evidence changed: {source}')
        copy(source, report / 'evidence' / name)
    top = ["README.md", "index.html", "model/best_full_gaussians.ply", "model/cloud.ply",
           "model/scene.json", "isaac/scene.usda", "isaac/appearance.png",
           "isaac/M-GS-new/appearance.png", "isaac/M-GS-old/appearance.png",
           "evidence/selected_config.json", "evidence/frame_manifest.csv"]
    top += sorted(p for p in full if p.startswith("media/"))
    data = dict(server_directory=str(bundle), archive=str(archive), archive_bytes=archive.stat().st_size,
                archive_sha256=sha(archive), artifact_manifest_sha256=sha(evidence/"artifact_manifest.json"),
                artifacts=[full[k] for k in top],
                training_checkpoints=[row for row in release["external_artifacts"]
                                      if Path(row["path"]).name.startswith("checkpoint_")])
    dump(report / 'evidence/delivery.json', data)


if __name__ == '__main__':
    main()
