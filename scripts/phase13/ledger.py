"""Collect light, append-only-at-source receipts including failed attempts for the study."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import REPO, fingerprint, read, sha, write

STUDY = REPO / "study/phase13"
DEFAULT = REPO.parent / "fly2twin_work/phase13_real2sim"
FIELDS = ("id run started updated operation main_pid invocation route split through completed reused "
          "elapsed_seconds wait_gpu_seconds stage_finish_s status exit_code error next raw_files raw_sha256").split()


def attempts(root):
    for path in sorted(root.glob("*/run_*/logs/*/attempt.json")):
        doc = read(path)
        if not doc["invocation"].startswith("python3 -m scripts.phase13 "):
            continue
        record = {k: doc[k] for k in FIELDS if k in doc}
        if (doc.get("status")=="running" and (root/"ops/fr3_train_interrupted_001/status.json").exists()
                and doc["id"]==read(root/"ops/fr3_train_interrupted_001/status.json")["id"]):
            record.update(receipt_status="running",status="interrupted",shell_exit=143,stage_exit=None,
                          last_logged_step=34700, restart_step=34500,
                          snapshot="ops/fr3_train_interrupted_001/process.txt")
        if doc["id"]=="1798022628784989891-resume":
            record.update(shell_exit=0, note="Early pause predates explicit exit_code field")
        record["receipt"] = str(path.relative_to(root))
        record["head"] = doc["code"]["head"]
        record["dirty"] = bool(doc["code"]["changes"])
        record["config_sha256"] = fingerprint(read(path.parents[2]/"run.json")["config"])
        record["attempt_sha256"] = sha(path)
        record["stages"] = {}
        for p in sorted(path.parent.glob("*.json")):
            s = read(p)
            if not isinstance(s, dict) or not s.get("stage") or p.stem != s["stage"]:
                continue
            record["stages"][p.stem] = {
                k: s[k] for k in ("status", "reason", "pid", "log", "exit_code", "seconds",
                                  "product", "identity", "gpu_before", "min_free_mib_sampled") if k in s}
            record["stages"][p.stem]["receipt_sha256"] = sha(p)
        yield record


def downloads(root):
    for p in sorted(root.glob("*/*_001/*.url")):
        q = p.with_suffix("")
        parts = {k: Path(str(q)+"."+k) for k in ("code", "pid", "url", "started", "ended", "sha256", "curl")}
        if not all(file.exists() for file in parts.values()):
            continue
        d = {k: file.read_text().strip() for k, file in parts.items() if k != "curl"}
        d.update(path=str(q.relative_to(root)), bytes=q.stat().st_size,
                 sha256=d["sha256"].split()[0], log=str(parts["curl"].relative_to(root)),
                 transfer=parts["curl"].read_text().strip().splitlines()[-1])
        d["pid"], d["exit_code"] = int(d["pid"]), int(d.pop("code"))
        yield d


def collect(root, target):
    db = read(target) if target.exists() else {}
    db.update(root=str(root), downloads=list(downloads(root)),
              runs=sorted(attempts(root), key=lambda d: d["id"]),
              modules=dict(vr="vr/README.md", habitat="habitat/STATUS.md", physical="physical/README.md"),
              lessons=[str(p.relative_to(STUDY)) for p in sorted((STUDY/"learn").glob("*.md"))])
    write(target, db)
    print(len(db["runs"]), "attempts,", len(db["downloads"]), "downloads")
    for r in db["runs"]:
        print(r["id"], r["run"].split("/")[-2:], r["status"], r.get("exit_code"), r.get("error",""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=STUDY/"runs.json")
    args = parser.parse_args()
    collect(args.root.resolve(), args.out)
