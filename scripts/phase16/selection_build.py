"""Build and reopen a committed Phase XVI ICL selection with admitted inputs only."""
import argparse
from pathlib import Path
import subprocess
import time

from scripts.phase12.runner import lock
from scripts.phase12.runtime import DEFAULT, REPO, config, read, sha
from scripts.phase14.jobs import Lab
from scripts.phase16.selection import GROUPS, H14, NEW, R16


LISTS = REPO / "study/phase14/lists"
BUILD_PLAN = LISTS / "build.json"
GALLERY_PLAN = LISTS / "gallery_low.json"
DEV_PLAN = LISTS / "dev.json"
POOL = H14 / "capture/build/data"
RIG = H14 / "rig"
REFERENCE = H14 / "capture/dev/data"
SELECTIONS = {
    "substitutions": NEW / "groups.json",
    "quota36": NEW / "groups_quota36.json",
    "quota18": NEW / "groups_quota18.json",
}


def committed(path):
    local = path.relative_to(REPO)
    version = subprocess.check_output(["git", "show", f"HEAD:{local}"], cwd=REPO)
    if version != path.read_bytes():
        raise ValueError(f"Commit the exact {local} before releasing build inputs")


class SelectionLab(Lab):
    def __init__(self, run, verify, selections, *, purpose="build"):
        self.cfg = config(DEFAULT)
        self.work = Path(self.cfg["work"])
        self.run = (R16 / run).resolve()
        if self.run.parent != R16 or not self.run.name.startswith(purpose + "_"):
            raise ValueError(f"Expected a Phase XVI {purpose} run directory")
        self.verify = verify
        self.attempt = str(time.time_ns())
        self.replayed, self.reused = [], []
        self.selections = selections
        self.run.mkdir(parents=True, exist_ok=True)

    def construct(self, group):
        choices = read(self.selections)[group]
        files = [POOL / "manifest.json"]
        files.extend(POOL / mode / (key + ".png") for key in choices for mode in ("rgb", "depth"))
        raw = self.run / "inputs" / group
        self.stage("inputs/" + group,
                   ["scripts.phase14.construct", "deliver", POOL, BUILD_PLAN, self.selections, group, raw],
                   [*files, BUILD_PLAN, self.selections])
        receipt = read(self.run / "_state/inputs" / (group + ".json"))
        opened = read(self.run / "_attempts" / receipt["attempt"] / "inputs" / group / "reads.json")
        roster_opens = {REPO / p for p in receipt["code"] if p.startswith("study/")}
        if set(opened) != set(map(str, files)) or roster_opens != {BUILD_PLAN, self.selections}:
            raise ValueError("Actual delivery reads differ from the admitted list")
        model = self.run / "build" / group
        self.stage("build/" + group, ["scripts.phase14.construct", "fuse", raw, model], [raw])
        folder = self.stage("package/" + group,
                            ["scripts.phase14.package", "mount", model, RIG, self.run / "package" / group],
                            [model, RIG])
        package = folder / "scene"
        self.stage("validate/" + group,
                   ["scripts.phase14.package", "reopen", model, raw, package, RIG, self.run / "validate" / group],
                   [model, raw, package, RIG])
        return package

    def observe(self, group, package, role, plan):
        name = ("observe/" if role == "gallery" else "diagnostic/") + group
        out = self.stage(name, ["scripts.phase14.observe", "--package", package, "--tag", "A_" + group,
                                "--out", self.run / name, "--requests", role, plan], [package, plan])
        manifest = read(out / role / "manifest.json")
        if manifest["requests_sha256"] != sha(plan) or manifest["errors"]:
            raise ValueError(f"Unexpected camera or render errors: {group}, {role}")
        return out / role

    def quality(self, group, observation):
        name = "quality/" + group
        self.stage(name, ["scripts.phase14.quality", "--request", DEV_PLAN, "--target", REFERENCE,
                          "--candidate", observation, "--split", "dev", "--run-id", self.run.name,
                          "--out", self.run / name], [DEV_PLAN, REFERENCE, observation], metrics=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="build_001")
    parser.add_argument("--selection", choices=SELECTIONS, default="substitutions")
    parser.add_argument("--groups", nargs="+", default=[GROUPS[0]])
    parser.add_argument("--through", choices=["build", "gallery", "quality"], default="quality")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    selection = SELECTIONS[args.selection]
    committed(selection)
    committed(REPO / "study/phase16/protocol.md")
    if not set(args.groups) <= set(read(selection)):
        raise ValueError("Only the committed groups can receive observations")
    lab = SelectionLab(args.run, args.verify, selection)
    with lock(lab.run / ".lock"):
        for group in args.groups:
            package = lab.construct(group)
            if args.through == "build":
                continue
            lab.observe(group, package, "gallery", GALLERY_PLAN)
            if args.through == "quality":
                diagnostics = lab.observe(group, package, "dev", DEV_PLAN)
                lab.quality(group, diagnostics)
    print("receipt", lab.attempt, "computed", len(lab.replayed), "verified", len(lab.reused), flush=True)


if __name__ == "__main__":
    main()
