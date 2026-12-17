"""Simulate a truncated downstream encode on an independent copy of a verified run."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from .runtime import REPO, files, read, sha, write


def exercise(source, root):
    if root.is_relative_to(source):
        raise ValueError("Choose an unused destination outside the original run")
    if read(source / "status.json")["status"] != "complete":
        raise ValueError("Finish and verify the original run before copying")
    root.mkdir(parents=True, exist_ok=False)
    run = root / source.name
    start = monotonic()

    def ignore(folder, members):
        return {".cache", "logs", "superseded", ".lock", "input"} if Path(folder) == source else set()

    # Copy real bytes. Never use hard links for a fault injection.
    shutil.copytree(source, run, symlinks=True, ignore=ignore)
    copy_s = monotonic() - start
    model = Path("train/model/export/gaussians.ply")
    relative = Path("media_C0_H2/native_clean.mp4")
    stage = relative.parts[0]
    movie = run / relative
    if movie.is_symlink() or movie.samefile(source / relative) or not movie.resolve().is_relative_to(run):
        raise ValueError("The test would modify the original film")
    receipt_path = run / "state" / f"{stage}.json"
    receipt = read(receipt_path)
    if receipt["files"] != files(run / stage) or files(run / "train") != read(run / "state/train.json")["files"]:
        raise ValueError("Incomplete copy before fault injection")
    reference = sha(source / relative)
    origin = sha(source / model)
    train_before = (run / model).stat().st_mtime_ns
    before = sha(run / "state/train.json")
    with movie.open("r+b") as handle:
        handle.truncate(4096)
    damaged = sha(movie)
    # The copy represents a stopped encoder. Preserve a separate stale downstream
    # delivery with a completed receipt to test validation as well as restart.
    write(receipt_path, {**receipt, "status": "running", "reason": "simulated interruption"})
    obsolete = run / "delivery/media/h2.mp4"
    if obsolete.is_symlink() or obsolete.samefile(source / "delivery/media/h2.mp4"):
        raise ValueError("Expected an independent copy of the offline delivery")
    with obsolete.open("r+b") as handle:
        handle.truncate(2048)
    proof = {"original": str(source), "copy": str(run), "copy_s": round(copy_s, 3),
             "unmodified_model_sha256": origin, "original_video_sha256": reference,
             "truncated_video_sha256": damaged, "fault": str(relative), "attempts": []}
    report = root / "recovery.json"
    write(report, proof)

    def invoke(command, label):
        log = root / f"{label}.log"
        process = [sys.executable, "-m", "scripts.phase12", command, str(run)]
        print(" ".join(process), flush=True)
        with log.open("x") as f:
            result = subprocess.run(process, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        status = read(run / "status.json")
        proof["attempts"].append({"operation": label, "exit": result.returncode,
                                  **{key: status.get(key) for key in ("id", "status", "elapsed_seconds", "reused",
                                                                       "completed", "wait_gpu_seconds", "error")}})
        write(report, proof)
        return result.returncode, status

    code, rejected = invoke("verify", "reject_partial")
    if code == 0 or stage not in str(rejected.get("error")) or rejected.get("completed"):
        raise ValueError("Incomplete media not rejected at the expected stage")
    code, restored = invoke("resume", "resume")
    if code or restored["status"] != "complete":
        raise ValueError("Resume did not complete. See resume.log in the exercise directory")
    archive = run / "superseded" / restored["id"]
    proof.update({
        "old_partial_archived": sha(archive / relative) == damaged,
        "stale_delivery_rejected": (archive / "delivery/media/h2.mp4").stat().st_size == 2048,
        "encoding_repeated": stage in restored["completed"],
        "delivery_matches_restored_movie": sha(obsolete) == sha(movie) != damaged,
        "identical_reencode": sha(movie) == reference,
        "original_movie_untouched": sha(source / relative) == reference,
        "unchanged_training": ("train" in restored["reused"] and "train" not in restored["completed"]
                               and sha(run / model) == origin == sha(source / model)
                               and (run / model).stat().st_mtime_ns == train_before
                               and sha(run / "state/train.json") == before),
        "no_new_simulation": not any(x == "dry" or x.startswith(("dev_", "pilot_", "film_"))
                                     for x in restored["completed"]),
    })
    code, checked = invoke("verify", "verify")
    proof["status"] = "PASS" if code == 0 and checked["status"] == "complete" and all(proof[k] for k in
         ("old_partial_archived", "stale_delivery_rejected", "encoding_repeated", "delivery_matches_restored_movie",
          "original_movie_untouched", "unchanged_training", "no_new_simulation")) else "FAIL"
    proof["total_seconds"] = round(monotonic() - start, 3)
    write(report, proof)
    print(report, proof["status"], flush=True)
    if proof["status"] != "PASS":
        raise RuntimeError("Restored data failed inspection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("exercise_root", type=Path)
    args = parser.parse_args()
    exercise(args.run.resolve(strict=True), args.exercise_root.resolve())
