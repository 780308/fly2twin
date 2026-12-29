"""Read-only archive checks for lock identity, chronology and blind trial fingerprints."""

from datetime import datetime
from .portable import E, fp, sha, load, require

# Match the frozen schema of the original blind receipt, not the order of the
# dictionary in the human-readable exported packet. Clock measurements vary.
CANDIDATE = """rank q g tool similarity points_sha index_sha support_sha matches depth
status inliers ransac_inliers inlier_fraction median_px estimate_c2w geo mesh render
raw z_sha pose_sha q_sha g_sha""".split()


def stable(v):
    if isinstance(v, dict):
        return {
            k: stable(x)
            for k, x in v.items()
            if k != "seconds" and not k.endswith("_s")
        }
    if isinstance(v, list):
        return [stable(x) for x in v]
    return v


def signature(frame):
    core = {key: frame[key] for key in ("A", "B", "C")}
    core["five"] = [{key: r.get(key) for key in CANDIDATE} for r in frame["five"]]
    return fp([stable(core), frame["plans"]])


def file_sha(path):
    return sha(path.read_bytes())


def assert_chronology(lock, history, release, seen, scored, trials, evaluation):
    def utc(stamp):
        stamp = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        require(stamp.tzinfo is not None, "ambiguous clock")
        return stamp

    ordered = list(
        map(
            utc,
            [
                history["development"]["committed"],
                seen["time"],
                scored["time"],
                history["calibration"]["committed"],
                lock["utc"],
                history["confirmation"]["committed"],
                release["started"],
                release["ended"],
                trials["time"],
                evaluation["started_after"],
                evaluation["finished"],
            ],
        )
    )
    require(
        ordered == sorted(ordered)
        and ordered[5] < ordered[6]
        and ordered[8] < ordered[-1],
        "lock or unblinding out of order",
    )


def lineage(lock):
    root = E.parents[2]
    history = load(E / "locks/history.json")
    for stage in ("development", "calibration", "confirmation"):
        rec = history[stage]
        require(file_sha(E / rec["manifest"]) == rec["sha256"], stage + " identity")
    require(
        file_sha(E.parent / "protocol.md") == load(E / "development.json")["protocol"]
        and history["tau"] == lock["tau"]["tau"]
        and history["selected"] == lock["baseline"],
        "development or threshold drift",
    )
    for section in ("gate", "deployed"):
        for name, expected in lock["code"][section].items():
            require(file_sha(root / name) == expected, "changed locked module: " + name)
    code = {
        p.relative_to(root).as_posix(): file_sha(p)
        for family in ("scripts", "recon", "recon_core")
        for p in (root / family).rglob("*.py")
        if "phase17" not in p.parts
    }
    code["scripts/phase12/server.json"] = file_sha(root / "scripts/phase12/server.json")
    require(fp(code) == lock["code"]["inherited"], "inherited code identity")
    release = load(E / "scene/release.json")
    files = E / "seals"
    seen, scored, trials, evaluation = [
        load(files / (s + ".json"))
        for s in ("old_blind_001", "old_eval_001", "sealed_001", "confirm_eval_001")
    ]
    assert_chronology(lock, history, release, seen, scored, trials, evaluation)
    require(
        seen["tau"] == file_sha(E / "tau.json")
        and scored["blind"] == file_sha(files / "old_blind_001.json")
        and trials["lock"] == file_sha(E / "locks/confirmation.json")
        and evaluation["blind"] == file_sha(files / "sealed_001.json"),
        "seal parent lost",
    )
    for batch, issued in release["datasets"].items():
        require(
            issued["confirmation_commit"] == history["confirmation"]["commit"]
            and issued["confirmation_lock_sha256"] == trials["lock"]
            and issued["poses_sha256"] == lock["scene_query_plans_sha256"][batch]
            and issued["rgb_n"] == 40
            and issued["role"] == "query_rgb_only",
            "unauthorized release",
        )
    require(
        set(release["datasets"]) == {"room17", "route17"}
        and len(trials["jobs"]) == len(lock["jobs"]) == 8,
        "incomplete release",
    )
    return trials, files


def verify_trials(data, lock):
    trials, files = lineage(lock)
    records = []
    for command in lock["jobs"]:
        name = command[command.index("--run") + 1]
        tag = (
            command[command.index("--descriptor") + 1]
            + "_"
            + command[command.index("--variant") + 1]
        )
        batch = name.split("_")[0]
        trial = trials["jobs"][name]
        ref = trials["jobs"][name[:-1] + "1"]
        require(
            data[batch][0]["parents"][name[:-1] + "1"]["seal"] == ref["launch"],
            "launch differs from export",
        )
        for k in ("rank", "scores", "inputs", "signatures"):
            require(trial[k] == ref[k], "repeat differs from original")
        records.append((batch, tag, trial))
    for batch, tag, name in [
        ("dev", "AlexNet_V11", "direct_dev_001"),
        ("dev", "AlexNet_V11", "direct_dev_002"),
        ("icl", "NetVLAD_V11", "direct_icl_net11_001"),
    ]:
        records.append((batch, tag, load(files / (name + ".json"))))
    for batch, tag, trial in records:
        groups = data[batch][0]["groups"]
        actual = {
            t: {q: signature(frame) for q, frame in groups[t].items()}
            for t in (tag + "_X", tag + "_SIFT")
        }
        require(actual == trial["signatures"], ("blind fingerprint", batch, tag))
    return len(records) * 80


def supplementary(lock):
    """Confirm that all exported receipts refer to this batch and trial series."""
    import csv
    import shlex
    from statistics import median
    from .portable import MAIN

    with (E / "seals/jobs.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    index = {(v["group"], v["run"]): v for v in events}
    require(len(index) == len(events), "duplicate job id")
    for cmd in lock["jobs"]:
        name = cmd[cmd.index("--run") + 1]
        r = index["operations", name]
        require(
            r["exit"] == "0"
            and shlex.split(r["command"]) == cmd
            and r["ended_utc"]
            <= index["operations", "confirm_seal_001"]["started_utc"],
            "wrong locked command or time",
        )
    for part in ["old", "confirmation"]:
        for run in load(E / f"review/{part}_receipts.json")["runs"]:
            for item, expected in run["public_evidence"].items():
                require(
                    file_sha(E / "review" / item) == expected,
                    ("independent artifact", item),
                )
            require(
                all(worker["exit"] == 0 for worker in run["workers"].values()),
                "independent task failed",
            )
    gallery = load(E / "scene/forensic_gallery.json")
    segments = gallery["records"]
    primary = load(E / "blind/route17.json.gz")["groups"][MAIN]
    require(
        len(segments) == 4
        and {q["id"] for f in segments.values() for q in f} == set(primary),
        "wrong gallery sample",
    )
    for segment, frames in segments.items():
        require(len(frames) == 10, "segment length")
        for frame in frames:
            findings = frame["ratios"]
            require(
                [r["g"] for r in findings]
                == [r["g"] for r in primary[frame["id"]]["five"]],
                "wrong top five",
            )
            for r in findings:
                require(
                    0
                    <= r["a_surface_match_5cm"]
                    <= r["projected_on_valid_a"]
                    <= r["projected"]
                    <= r["query_w_sampled"]
                    and r["a_surface_match_5cm"] / r["query_w_sampled"]
                    == r["a_surface_match_ratio"],
                    "surface count",
                )
        require(
            median(max(t["a_surface_match_ratio"] for t in r["ratios"]) for r in frames)
            == gallery["summary"][segment]["best_of_5_median"],
            "gallery coverage",
        )
    viewer = load(E / "review/delivery.json")
    for k, v in viewer["parents"].items():
        require(file_sha(E / "review" / (k + ".json")) == v, k)
    require(
        file_sha(E.parents[2] / "scripts/phase17/inspector/index.html")
        == viewer["entry_sha256"]["index.html"],
        "viewer changed",
    )
