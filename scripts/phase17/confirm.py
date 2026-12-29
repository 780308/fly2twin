"""Strict release order. Only the score verb opens the truth exports."""

import argparse
from pathlib import Path
import subprocess
import sys

from scripts.phase12.runtime import read, write, sha, fingerprint, files, now, revision
from scripts.phase16.transport import dependencies
from scripts.phase16.deploy import data_inputs, protect
from .paths import R, E, REPO, F, NEW, conditions, inputs
from .deploy import LIBS, source_hashes
from .recover import expect
from .audit import direct

LOCK = E / "locks/confirmation.json"
SEALED = R / "sealed_001"
EVALUATED = R / "confirm_eval_001"
ROOTS = dict(room17="new_room_001", route17="old_route_001")


def jobs():
    for batch in NEW:
        for desc, var in conditions(batch):
            for i in range(1, 3 if (desc, var) == ("AlexNet", "V11") else 2):
                yield batch, desc, var, f"{batch}_{desc}_{var}_{i:03d}"


def command(batch, desc, var, name):
    p = inputs(batch)
    return [
        sys.executable,
        "-B",
        "-m",
        "scripts.phase17.deploy",
        "--scene",
        str(p["scene"]),
        "--local",
        str(p["local"]),
        "--cameras",
        str(p["cameras"]),
        "--query",
        str(p["query"] / "rgb"),
        "--variant",
        var,
        "--descriptor",
        desc,
        "--run",
        name,
        "--research",
    ]


def code():
    inherited = {
        str(p.relative_to(REPO)): sha(p)
        for base in ("scripts", "recon", "recon_core")
        for p in sorted((REPO / base).rglob("*.py"))
        if "phase17" not in p.parts
    }
    inherited["scripts/phase12/server.json"] = sha(REPO / "scripts/phase12/server.json")
    extra = [
        Path(__file__),
        *(
            Path(__file__).parent / n
            for n in ("audit.py", "evaluate.py", "development.py")
        ),
        *sorted((Path(__file__).parent / "scene").glob("*.py")),
    ]
    return dict(
        inherited=fingerprint(inherited),
        deployed=source_hashes(),
        gate={str(f.relative_to(REPO)): sha(f) for f in extra},
    )


def models():
    weights = {k: sha(dependencies(k)[0]) for k in ("AlexNet", "NetVLAD", "X")}
    ext = dependencies("NetVLAD")[1]
    for name, root, rel in [
        ("kornia", F / "tools/kornia", F),
        ("hloc", ext / "hloc-src/hloc", ext),
    ]:
        weights[name] = fingerprint(
            {str(p.relative_to(rel)): sha(p) for p in sorted(root.rglob("*.py"))}
        )
    weights.update({name: sha(R / "components" / name) for name in LIBS})
    return weights


def assets(batch):
    p = inputs(batch)
    return protect(data_inputs(p["scene"], p["local"], p["cameras"]))


def constants():
    return {
        str(f.relative_to(REPO)): sha(f)
        for f in [
            E / "development.json",
            E / "tau.json",
            E / "baseline.json",
            E / "calibration.json",
            E.parent / "protocol.md",
            E / "scene/design.json",
            E / "components/fixtures.json",
            REPO / "study/phase16/protocol.md",
            REPO / "study/phase16/evidence/locks/development.json",
        ]
    }


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    plans = {}
    geometry = {}
    for batch in NEW:
        p = inputs(batch)
        assert not p["query"].exists()
        folder = R / "scene" / ROOTS[batch] / "design"
        g = read(folder / "geometry.json")
        assert g["geometry_only"] and g["query_n"] == 40 and g["gallery_n"] == 96
        assert all(
            v["near_duplicates_at_5cm_and_5deg"] == 0
            for v in g["partition_check"].values()
        )
        plans[batch] = sha(folder / "query_poses.json")
        assert plans[batch] == g["query_poses_sha256"]
        geometry[batch] = dict(
            scene=g["scene"],
            world=g["world"],
            seed=g["seed"],
            split=g["partition_check"],
            candidates=sha(folder / "candidates.json"),
            geometry=sha(folder / "geometry.json"),
            poses=[r["id"] for r in read(folder / "query_poses.json")["frames"]],
        )
    write(
        LOCK,
        dict(
            utc=now(),
            base=revision()["head"],
            code=code(),
            models=models(),
            constants=constants(),
            scene_query_plans_sha256=plans,
            geometry=geometry,
            assets={b: assets(b) for b in NEW},
            roles=dict(
                lead="gpt-6.3-astra xhigh",
                scene="gpt-6.2-sol xhigh",
                components="gpt-6.2-sol xhigh",
                independent="gpt-6.2-astra xhigh",
                coordinator="main, release and evaluation",
            ),
            config=read(E / "development.json")["conditions"],
            tau=read(E / "tau.json"),
            baseline=read(E / "baseline.json")["selected"],
            preregistered="All A/B/C per protocol, fixed primary AlexNet_V11_X, no extra nomination; first run only.",
            resources=dict(
                gpu_lock=".phase12-gpu0.lock",
                gpu_mib=4100,
                disk_gib=50,
                threads=[4, 1, 4],
                python=sys.version,
                environment=sha(R / "env"),
                opencv="4.11.0",
                numpy="1.26.4",
                torch="2.7.0+cu128",
            ),
            on_failure="Preserve original evidence; stop before scoring, new IDs for all affected groups. No outcome tuning.",
            release='python -B -m scripts.phase17.scene.release --root "$R/scene" --commit CONFIRM_SHA',
            jobs=[command(*job) for job in jobs()],
            sequence=["run", "seal", "score"],
            check="2 batches x 3 retrievals x 2 matchers x 40 x 5 plus primary duplicate per batch; actual triggers; no W or labels; identical repeat signatures",
        ),
    )
    print(sha(LOCK), plans)


def authorized():
    lock = read(LOCK)
    expect(
        lock["code"] == code()
        and lock["models"] == models()
        and lock["constants"] == constants(),
        "locked implementation changed",
    )
    expect(lock["jobs"] == [command(*job) for job in jobs()], "commands changed")
    for batch in NEW:
        p = inputs(batch)
        issued = read(p["query"] / "release_receipt.json")
        commit = issued["confirmation_commit"]
        body = subprocess.check_output(
            ["git", "show", f"{commit}:{LOCK.relative_to(REPO)}"]
        )
        expect(
            LOCK.read_bytes() == body
            and sha(LOCK) == issued["confirmation_lock_sha256"]
            and issued["poses_sha256"] == lock["scene_query_plans_sha256"][batch]
            and assets(batch) == lock["assets"][batch],
            "input binding",
        )
        manifest = read(p["query"] / "manifest.json")
        expect(
            sha(p["query"] / "manifest.json") == issued["manifest_sha256"]
            and [r["id"] for r in manifest["frames"]]
            == lock["geometry"][batch]["poses"],
            "query roster",
        )
        expect(
            all(
                sha(p["query"] / r["rgb"]) == r["sha256"]["rgb"]
                for r in manifest["frames"]
            ),
            "query files",
        )
    return lock


def run():
    authorized()
    if SEALED.exists():
        raise FileExistsError("Already sealed")
    for job in jobs():
        name = job[-1]
        cmd = command(*job)
        if (R / "deploy" / name).exists():
            subprocess.run(cmd, check=True)
        else:
            subprocess.run([str(R / "job"), name, *cmd], check=True)


def seal():
    lock = authorized()
    audits = {}
    for batch, desc, var, name in jobs():
        root = R / "deploy" / name
        parents = read(root.with_suffix(".launch.json"))["parents"]
        expected = lock["assets"][batch].copy()
        expected.update(
            {
                "/input/query/" + row["rgb"]: row["sha256"]["rgb"]
                for row in read(inputs(batch)["query"] / "manifest.json")["frames"]
            }
        )
        params = parents["parameters"]
        expect(
            parents["data"] == expected
            and params["descriptor"] == desc
            and params["variant"] == var
            and params["research"]
            and parents["code"] == lock["code"]["deployed"]
            and all(lock["models"][k] == v for k, v in parents["models"].items()),
            "wrong inputs",
        )
        result = direct(root)
        if name.endswith("_002"):
            first = audits[name[:-1] + "1"]
            for key in ("signatures", "rank", "scores", "inputs"):
                expect(first[key] == result[key], ("nondeterminism", name, key))
        audits[name] = result
    assert len(audits) == 8
    SEALED.mkdir()
    write(SEALED / "seal.json", dict(time=now(), lock=sha(LOCK), jobs=audits))
    print("SEALED", len(audits), "paired tool runs", sha(SEALED / "seal.json"))


def score():
    lock = authorized()
    seal = read(SEALED / "seal.json")
    expect(
        seal["lock"] == sha(LOCK) and set(seal["jobs"]) == {job[-1] for job in jobs()},
        "missing job",
    )
    for *_, name in jobs():
        root = R / "deploy" / name
        expect(
            sha(root.with_suffix(".launch.json")) == seal["jobs"][name]["launch"]
            and files(root) == read(root.with_suffix(".launch.json"))["products"],
            "damaged blind evidence",
        )
    EVALUATED.mkdir()
    from .evaluate import assess, truth

    for batch in NEW:
        path = Path(read(R / "scene/inputs.json")[batch]["truth"])
        expect(sha(path) == lock["scene_query_plans_sha256"][batch], "unapproved truth")
        gt = truth(batch)
        combined = {}
        for b, desc, var, name in jobs():
            if b != batch or name.endswith("_002"):
                continue
            root = R / "deploy" / name
            groups = read(root / "visual/features.json")
            decisions = read(root / "decisions.json")
            combined.update(assess(groups, decisions, gt))
        assert len(combined) == 6
        write(EVALUATED / (batch + ".json"), dict(gt=gt, results=combined))
    write(
        EVALUATED / "seal.json",
        dict(
            started_after=seal["time"],
            finished=now(),
            blind=sha(SEALED / "seal.json"),
            files=files(EVALUATED),
        ),
    )
    print("SCORED", sha(EVALUATED / "seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("freeze", "run", "seal", "score"))
    globals()[ap.parse_args().step]()
