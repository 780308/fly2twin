"""Read-only end-of-phase audit on the original server. Never issue or score queries."""

import subprocess
from pathlib import Path
from scripts.phase12.runtime import read, sha, files
from ..paths import E, R, WORK, OLD, NEW, conditions, old_root
from ..portable import require, load
from ..confirm import authorized, jobs
from ..scene.release import LOCK_FILE, authorize, renderer_inputs, verify_output
from ..audit import direct, history
from ..old_triggers import check
from ..verify import validate


def release_check():
    gates = read(E / "locks/history.json")
    # Invalid syntax, unrecognized revision, and a real ancestor predating the lock.
    failures = []
    for rev in ("bad", "0" * 40, gates["development"]["commit"]):
        try:
            authorize(rev, LOCK_FILE)
        except (ValueError, subprocess.CalledProcessError) as error:
            failures.append(type(error).__name__)
        else:
            raise ValueError("Accepted a revision without the locked release plan")
    lock, plans, sources = authorize(gates["confirmation"]["commit"], LOCK_FILE)
    for batch in NEW:
        item, plan, mounts = renderer_inputs(R / "scene", batch, plans, lock)
        verify_output(item["query"], mounts, plans[batch])
        require(
            sha(item["truth"]) == plans[batch]
            and len(plan["frames"]) == 40
            and sources
            == read(item["query"] / "release_receipt.json")["release_code_sha256"],
            "release content",
        )
    print(
        "release 80 confirmed positions and RGB digests checked. Rejected authorizations:",
        failures,
        flush=True,
    )


def frozen_inputs():
    development = read(E / "development.json")
    n = 0
    for group in development["parents"].values():
        for rel, value in group.items():
            require(sha(WORK / rel) == value, rel)
            n += 1
    print(n, "historical input and upstream receipt digests verified", flush=True)
    locked = authorized()
    require(
        sha(R / "env")
        == locked["resources"]["environment"]
        == sha(Path(__file__).with_name("env")),
        "environment",
    )
    for tag in ("old_blind_001", "old_eval_001", "sealed_001", "confirm_eval_001"):
        path = R / tag
        require(sha(path / "seal.json") == sha(E / "seals" / (tag + ".json")), tag)
        for name, digest in read(path / "seal.json").get("files", {}).items():
            require(sha(path / name) == digest, name)
            if tag in ("old_eval_001", "confirm_eval_001"):
                require(
                    load(E / "truth" / (name + ".gz")) == read(path / name),
                    "numeric truth export",
                )
    print(
        "locked dependencies, four seal files and separate evaluations verified",
        flush=True,
    )


def prior_replay():
    for batch in OLD:
        blind = read(R / "old_blind_001" / (batch + ".json"))
        for name, digest in blind["parents"].items():
            pool = R / "restore_001" / batch / name
            visual = R / "visual_001" / batch / name
            validate(pool)
            require(
                validate(visual)["input"] == sha(pool / "receipt.json")
                and sha(visual / "receipt.json") == digest,
                "replay parent",
            )
        for desc, var in conditions(batch):
            tag = desc + "_" + var
            base = R / "old_triggers_001" / batch / tag
            ref = old_root(batch, desc, var)
            ranking = ref / "rank" if batch == "icl" else ref / "rank" / desc / var
            seal = read(base / "seal.json")
            recorded = files(base)
            recorded.pop("seal.json")
            require(
                sha(ranking / "ranks.json") == seal["rank"]
                and seal["files"] == recorded
                and seal["x"]
                == sha(
                    R
                    / "restore_001"
                    / batch
                    / (tag if batch == "icl" else "hall")
                    / "receipt.json"
                ),
                "trigger parent",
            )
            check(base, batch, tag)
        print(
            "verified full recovery, render archive, actual triggers", batch, flush=True
        )
    for name in sorted((R / "audits").glob("direct_*.json")):
        batch = name.stem.split("_")[1]
        require(
            history(batch, name.stem) == read(name)
            and sha(name) == sha(E / "seals" / name.name),
            "direct vs archived history",
        )


def current():
    sealed = read(R / "sealed_001/seal.json")
    for *_, name in jobs():
        require(direct(R / "deploy" / name) == sealed["jobs"][name], name)
        print(name, "sealed blind record revalidated", flush=True)
    for p in read(E / "cases.json"):
        if p["q"]:
            require(sha(R / "panels_001" / p["path"]) == p["sha256"], p["path"])
    for key, digest in read(E / "review/delivery.json")["entry_sha256"].items():
        require(sha(R / "inspector_001" / key) == digest, key)
    print("PASS 8 trials, 9 case panels and offline review assets", flush=True)


if __name__ == "__main__":
    frozen_inputs()
    release_check()
    prior_replay()
    current()
