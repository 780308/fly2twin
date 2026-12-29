"""Run before looking at any new verifier score."""

import csv
import gzip
from scripts.phase12.runtime import write, sha, now, fingerprint
from scripts.phase16.transport import WEIGHTS
from scripts.phase14.localize.pnp import CONFIG
from .paths import D, E, OLD, NEW, REPO, conditions, old_root, inputs, WORK


def main():
    old = REPO / "study/phase16/evidence"
    with gzip.open(old / "tables/queries.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    cases = {}
    inventory = {}
    for batch in OLD:
        p = inputs(batch)
        rr = old_root(batch, "AlexNet", "V11")
        r = [x for x in rows if x["run"] == rr.name and x["tag"] == "AlexNet_V11_A_X"]
        assert len(r) == 40
        cases[batch] = [
            next(
                iter(
                    sorted(
                        x["q"]
                        for x in r
                        if int(x["solved5"]) == n and (not n or x["C"] == "1")
                    )
                ),
                None,
            )
            for n in (0, 1, 2)
        ]
        sources = [
            p["local"] / "manifest.json",
            p["cameras"],
            *(p["query"] / "rgb").glob("*_h018.png"),
        ]
        for desc, var in conditions(batch):
            root = old_root(batch, desc, var)
            rank = root / "rank" if batch == "icl" else root / "rank" / desc / var
            sources.append(rank.with_suffix(".receipt.json"))
            for tool in ("X", "SIFT"):
                dirs = (
                    [root / tool]
                    if batch == "icl"
                    else sorted((root / "full" / tool).glob("shard_*"))
                )
                for folder in dirs:
                    sources.extend(
                        folder / name
                        for name in ("match.receipt.json", "solve.receipt.json")
                    )
                sources.append(root / "choice" / f"{desc}_{var}_A_{tool}.receipt.json")
        inventory[batch] = {
            str(x.relative_to(WORK)): sha(x) for x in sorted(set(sources))
        }
    lock = dict(
        time=now(),
        base="2a8aa851de645dc465581ddaf7f63a4a444352de",
        task=sha(
            REPO.parent / "fly2twin/Fly2Twin_Phase17_Pose_Verification_Codex_Prompt.md"
        ),
        protocol=sha(D / "protocol.md"),
        archive=sha(old / "bundles/index.json"),
        parents=inventory,
        seen=OLD,
        unseen=NEW,
        conditions={b: list(conditions(b)) for b in OLD + NEW},
        tools=["X", "SIFT"],
        weights=WEIGHTS,
        top=5,
        pnp=CONFIG,
        examples=cases,
        anchors=["new2_01_h018", "confirm1_08_h018", "confirm3_08_h018"],
        seeds=[13, 918286, 17017, 17051],
        grid=[8, 16, 18, 4, 8],
        fit_radius=3,
        min_support=[32, 4],
        depth_edge=[0.02, 0.01],
        texture=5,
        controls=dict(yaw=[5, 90, 180], right=[0.05, 1.25]),
        A=[
            "B0",
            "rank",
            "median",
            "fraction",
            "B-geo",
            "MeshLoc",
            "InLoc",
            "V-base",
            "V-common",
            "V-held",
            "V-all",
            "V-random",
        ],
        B="single and all B0, reject strictly above max dev+icl correct single, none keep",
        C=["same", "fallback", "compare"],
        extra=None,
        main="AlexNet_V11_X",
        gates=dict(
            A=[2, 3, 0, 0], B=[3, 2, 5, 2, 2, 0], C="positive and no new severe"
        ),
        budgets=dict(disk_gib=160, gpu_h=4),
        external=[
            "b4c42de09d288f35e65ec0156608c704d6176b4f",
            "c082d2c827b5ac8c7d27fe0f7a2eb83917029301",
        ],
    )
    if (E / "development.json").exists():
        raise FileExistsError("Lock already exists")
    write(E / "development.json", lock)
    print(cases, fingerprint(lock))


if __name__ == "__main__":
    main()
