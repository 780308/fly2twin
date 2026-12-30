"""Blind CPU/GPU deployment. Default V00 + AlexNet + X + B0 returns every solved winner."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from scripts.phase12.runtime import (
    DEFAULT,
    REPO,
    read,
    write,
    files,
    sha,
    revision,
    now,
    storage,
    fingerprint,
)
from scripts.phase16.deploy import (
    data_inputs,
    namespace,
    software,
    ro_bind,
    protect,
    opened_data,
    render,
)
from scripts.phase16.transport import dependencies
from scripts.phase16.freeze import D as D16, LOCK
from scripts.phase16.ranking import retrieve
from scripts.phase16.decision import top
from .paths import R, F, E, WORK
from .policy import GEOMETRY, VISION, rerank, refuse, second, apply, response_fields
from .online import localize, arrange, requests, query_images
from .verify import evaluate
from .sandbox import isolated

LIBS = ("libphase17_vlfeat.so", "src/vlfeat/bin/glnxa64/libvl.so")
BASE = Path("/input")
TAU_SHA = "34122a87b4c856764de942a6a46ce24dac95d59d7e42b9c938d4744513e4a7ee"


def parameters(args):
    return {
        k: getattr(args, k)
        for k in (
            "descriptor",
            "variant",
            "tool",
            "strategy",
            "reject",
            "second",
            "research",
        )
    }


def inputs_for_worker():
    return dict(
        scene=BASE / "scene",
        local=BASE / "local",
        cameras=BASE / "cameras.json",
        query=BASE / "query",
    )


def simple(pool):
    return {
        tag: {q: dict(five=five) for q, five in queries.items()}
        for tag, queries in pool.items()
    }


def trigger(root, rule, p, rank, tag, primary, xbank):
    """Only X's no-pose queries or its returned single reference enter the second matcher."""
    dest = root / ("trigger_" + rule)
    dest.mkdir()
    pairs = requests(primary, rule)
    tick = perf_counter()
    extra = localize(dest / "SIFT", p, "SIFT", pairs)
    local_s = perf_counter() - tick
    if rule == "compare" and pairs:
        pool = arrange(
            dest / "pool",
            p["query"],
            rank,
            tag,
            {"X": xbank, "SIFT": (dest / "SIFT", extra)},
        )
        checked = evaluate(
            dest / "pool",
            dest / "visual",
            p,
            external=False,
            save=False,
            mode="cross",
            isolation=isolated,
        )
    else:
        checked = {
            tag + "_X": {q: dict(five=v) for q, v in primary.items()},
            tag + "_SIFT": {},
        }
        for q, five in primary.items():
            rows = [
                dict(
                    extra.get((q, r["g"]), dict(status="NOT_REQUESTED", g=r["g"])),
                    rank=r["rank"],
                )
                for r in five
            ]
            checked[tag + "_SIFT"][q] = dict(five=rows)
    decisions = {}
    for q, frame in checked[tag + "_X"].items():
        start = perf_counter()
        plan = second(frame, checked[tag + "_SIFT"][q], rule)
        decisions[q] = dict(plan=plan, selection_s=perf_counter() - start)
    write(
        dest / "result.json",
        dict(
            rule=rule,
            pairs=pairs,
            triggered=len({q for q, g in pairs}),
            local_s=local_s,
            seconds=perf_counter() - tick,
            decisions=decisions,
        ),
    )
    return decisions, checked


def deliver(tag, features, plans, rank, root, tool, strategy="B0"):
    result = {}
    for q, (plan, duration) in plans.items():
        frame = features[tag + "_" + tool][q]
        original = plan["original"]
        chosen = plan["rank"]
        selected = features[tag + "_" + (plan["tool"] or tool)][q]
        row = selected["five"][chosen - 1] if chosen else None
        if row and (row["status"] != "SOLVED" or row["rank"] != chosen):
            raise ValueError(f"{q}: chosen candidate is unsolved or out of order")
        component_s = sum(rank["query_s"][q].values()) + duration
        for queries in features.values():
            for r in queries[q]["five"]:
                component_s += sum(
                    r.get(k, 0.0) for k in ("match_s", "filter_s", "pnp_s")
                )
                if "render" in r:
                    rec = r["render"][0]
                    component_s += (
                        rec["render_s"] + rec["score_s"] + rec.get("inloc_s", 0.0)
                    )
        result[q] = dict(
            **response_fields(plan, strategy),
            pose=row["estimate_c2w"] if row else None,
            original=frame["five"][original - 1]["g"] if original else None,
            final=row["g"] if row else None,
            final_tool=(plan["tool"] or tool) if row else None,
            evidence=plan["verified"],
            score=plan["d"],
            threshold=plan["tau"],
            rejected=plan["rejected"],
            reason=plan["reason"],
            selection_s=duration,
            component_s=component_s,
        )
    write(root / "poses.json", result)


def run(args, root):
    t = perf_counter()
    p = inputs_for_worker()
    render(root / "gallery")
    manifest = read(root / "gallery/receipt.json")
    tag = args.descriptor + "_" + args.variant
    rank_dir = retrieve(
        root / "rank",
        p["query"],
        root / "gallery" / args.variant,
        args.descriptor,
        args.variant,
        eligibility=manifest["candidate_gallery_ids"],
    )
    rank = read(rank_dir / "ranks.json")
    pairs = [(q, g) for q, line in sorted(top(rank["ranking"]).items()) for g in line]
    banks = {
        tool: (root / tool, localize(root / tool, p, tool, pairs))
        for tool in (("X", "SIFT") if args.research else (args.tool,))
    }
    pool = arrange(root / "pool", p["query"], rank, tag, banks)
    main = tag + "_" + args.tool
    tau = read(E / "tau.json")["tau"] if args.research or args.reject else {}
    visual = args.research or args.strategy in VISION or args.reject
    if visual:
        mode = "full" if args.research else ("single" if args.reject else "a")
        features = evaluate(
            root / "pool",
            root / "visual",
            p,
            mode=mode,
            external=args.research or args.strategy == "InLoc",
            save=args.research,
            isolation=isolated,
        )
    else:
        features = simple(pool)
    selected = {}
    if args.research:
        results = apply(features, tau)
        write(root / "decisions.json", results)
        for rule in ("fallback", "compare"):
            actual, _ = trigger(root, rule, p, rank, tag, pool[main], banks["X"])
            for q, item in actual.items():
                if item["plan"] != results[main][q]["plans"]["C/" + rule]:
                    raise ValueError("Real trigger diverged from all-pairs audit")
        selected = {
            q: (item["plans"]["B0"], item["selection_s"])
            for q, item in results[main].items()
        }
    elif args.second:
        actual, features = trigger(
            root, args.second, p, rank, tag, pool[main], banks["X"]
        )
        selected = {
            q: (item["plan"], item["selection_s"]) for q, item in actual.items()
        }
    else:
        for q, frame in features[main].items():
            tick = perf_counter()
            plan = (
                refuse(frame, "V-held", tau)
                if args.reject
                else rerank(frame, args.strategy)
            )
            selected[q] = (plan, perf_counter() - tick)
    deliver(tag, features, selected, rank, root, args.tool, args.strategy)
    write(
        root / "blind.json",
        dict(
            time=now(),
            wall_s=perf_counter() - t,
            queries=len(selected),
            parameters=parameters(args),
            poses=sha(root / "poses.json"),
            pool=sha(root / "pool/receipt.json"),
        ),
    )


def source_hashes():
    paths = [
        REPO / "scripts" / name
        for name in (
            # Transitive imports of the gallery and visual workers (strace).
            "phase8/scene/build_room.py",
            "phase9/navigation/package.py",
            "phase9/review_completion/audit_assets.py",
            "phase9/visual/input_data.py",
            "phase10/audit/recompute_views.py",
            "phase10/audit/reopen_assets.py",
            "phase10/display/layout.py",
            "phase10/display/package.py",
            "phase12/appearance.py",
            "phase12/appearance_package.py",
            "phase12/appearance_sources.py",
            "phase12/stages.py",
            "phase16/__init__.py",
            "phase16/series.py",
            "phase17/__init__.py",
            "phase12/runtime.py",
            "phase12/runner.py",
            "phase12/server.json",
            "phase13/mesh.py",
            "phase13/blind.py",
            "phase14/localize/pnp.py",
            "phase15/pixels.py",
            "phase15/replay.py",
            "phase15/geometry.py",
            "phase15/intake.py",
            "phase15/anonymous.py",
            "phase16/transport.py",
            "phase16/ledger.py",
            "phase16/ranking.py",
            "phase16/gallery.py",
            "phase16/gallery_sandbox.py",
            "phase16/freeze.py",
            "phase16/pairs.py",
            "phase16/deploy.py",
            "phase16/alex.py",
            "phase16/vpr.py",
            "phase16/decision.py",
        )
    ]
    paths += [
        Path(__file__).parent / n
        for n in (
            "deploy.py",
            "online.py",
            "policy.py",
            "recover.py",
            "sandbox.py",
            "support.py",
            "verify.py",
            "visual.py",
            "visual.usda",
            "worker.py",
            "paths.py",
            "components/geometry.py",
            "components/appearance.py",
        )
    ]
    paths.extend(REPO / name for name in (
        "recon/__init__.py", "recon/geometry/__init__.py", "recon/geometry/transforms.py",
        "recon/io/__init__.py", "recon/io/common.py", "recon_core/__init__.py",
        "recon_core/io.py",
    ))
    return {str(p.relative_to(REPO)): sha(p) for p in paths}


def audit_dependencies(root, known):
    """Do not certify a cache with new, untracked imports in nested workers."""
    opened = set()
    pattern = re.compile(r"= \d+<(?:" + re.escape(str(REPO)) + r"|/app)/((?:scripts|recon|recon_core)/[^>]+\.py)>$")
    for trace in (root / "opens", root / "gallery/opens", *root.rglob("open.trace")):
        with trace.open(errors="replace") as stream:
            for line in stream:
                match = pattern.search(line.rstrip())
                if match:
                    opened.add(match[1])
    missing = opened.difference(known)
    if missing:
        raise ValueError(f"Add worker imports to source_hashes before reuse: {sorted(missing)}")


def launch(args, root):
    data = data_inputs(args.scene, args.local, args.cameras)
    queries = query_images(args.query)
    excluded = sum(1 for p in args.query.glob("*.png") if p not in queries)
    if excluded:
        print(f"Using {len(queries)} *_h018.png frames, excluding {excluded} other PNGs")
    if args.research and len(queries) != 40:
        raise ValueError("Research mode requires exactly 40 low-view RGB images")
    data.update({"/input/query/rgb/" + q.name: q for q in queries})
    params = parameters(args)
    cmd = namespace()
    software(cmd)
    ro_bind(cmd, Path(__file__).with_name("visual.usda"))
    config = [D16 / "protocol.md", LOCK / "development.json"]
    if args.research or args.reject:
        if sha(E / "tau.json") != TAU_SHA:
            raise ValueError("Wrong calibration version")
        config.append(E / "tau.json")
    if args.research or args.strategy == "InLoc":
        config.extend(R / "components" / name for name in LIBS)
    for f in config:
        ro_bind(cmd, f)
    for dst, src in data.items():
        ro_bind(cmd, src.resolve(), dst)
    models = {}
    for kind in (args.descriptor, args.tool):
        model, external = dependencies(kind)
        if model:
            models[kind] = sha(model)
            ro_bind(cmd, model)
        if kind == "NetVLAD":
            ro_bind(cmd, external / "hloc-src/hloc")
            models["hloc"] = fingerprint(
                {
                    str(p.relative_to(external)): sha(p)
                    for p in sorted((external / "hloc-src/hloc").rglob("*.py"))
                }
            )
    if args.tool == "X":
        ro_bind(cmd, F / "tools/kornia")
        models["kornia"] = fingerprint(
            {
                str(p.relative_to(F)): sha(p)
                for p in sorted((F / "tools/kornia").rglob("*.py"))
            }
        )
        ro_bind(cmd, "/sys")
        for dev in (
            "/dev/nvidia0",
            "/dev/nvidiactl",
            "/dev/nvidia-uvm",
            "/dev/nvidia-uvm-tools",
        ):
            cmd += ["--dev-bind", dev, dev]
        mutex = WORK / ".phase12-gpu0.lock"
        cmd += ["--bind", str(mutex), str(mutex)]
    parents = dict(
        parameters=params,
        data=protect(data),
        models=models,
        code=source_hashes(),
        config={str(f): sha(f) for f in config},
    )
    git = revision()
    document = root.with_suffix(".launch.json")
    if document.exists():
        old = read(document)
        if (
            old.get("exit") != 0
            or old["parents"] != parents
            or old.get("status") != "complete"
            or old["products"] != files(root)
        ):
            raise ValueError(
                "Changed parents, incomplete or damaged output. Preserve it and use a new run ID."
            )
        print("VERIFIED", root)
        return
    root.mkdir(parents=True, exist_ok=False)
    cmd += [
        "--setenv",
        "SCENE_CODE_REV",
        git["head"],
        "--bind",
        str(root),
        str(root),
        "--chdir",
        str(REPO),
        "--",
        "strace",
        "-qq",
        "-z",
        "-yy",
        "-s",
        "1024",
        "-e",
        "trace=open,openat,openat2",
        "-o",
        str(root / "opens"),
        sys.executable,
        "-B",
        "-m",
        "scripts.phase17.deploy",
        "--worker",
        "--run",
        args.run,
    ]
    for k, v in params.items():
        if v:
            cmd += ["--" + k] + ([] if v is True else [v])
    rec = dict(
        started=now(),
        status="running",
        parents=parents,
        cli=sys.argv,
        git=git,
        mounts={k: str(p) for k, p in data.items()},
        input_counts=dict(low_view=len(queries), other_png=excluded),
        cmd=cmd,
        free_gib=storage(read(DEFAULT), root),
    )
    t = perf_counter()
    with (root / "log").open("xb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        rec.update(pid=proc.pid)
        write(document, rec)
        rc = proc.wait()
    rec.update(exit=rc, ended=now(), seconds=perf_counter() - t, status="failed")
    write(document, rec)
    if rc:
        raise RuntimeError(f"Execution failure: {root}/log")
    audit_dependencies(root, parents["code"])
    opened = opened_data(root / "opens")
    if set(opened) - set(data) or any(
        k not in opened for k in data if k.startswith("/input/query/rgb/")
    ):
        raise ValueError("Unexpected deployment inputs")
    if protect(data) != parents["data"] or source_hashes() != parents["code"]:
        raise RuntimeError("Input drift during job")
    blind = read(root / "blind.json")
    if (blind["queries"] != len(queries)
            or blind["poses"] != sha(root / "poses.json")
            or set(read(root / "poses.json")) != {p.stem for p in queries}):
        raise ValueError("Incomplete responses")
    rec.update(status="complete", products=files(root), opened=opened)
    write(document, rec)
    print(
        "BLIND",
        root,
        len(queries),
        round(rec["seconds"], 2),
        "s",
        sha(document),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "local", "cameras", "query"):
        ap.add_argument("--" + name, type=Path)
    ap.add_argument("--run", required=True)
    ap.add_argument("--variant", choices=["V00", "V11"], default="V00")
    ap.add_argument("--descriptor", choices=["AlexNet", "NetVLAD"], default="AlexNet")
    ap.add_argument("--tool", choices=["X", "SIFT"], default="X")
    ap.add_argument("--strategy", choices=GEOMETRY + VISION, default="B0")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--reject",
        action="store_true",
        help="Only check original single solutions using V-held",
    )
    mode.add_argument("--second", choices=["fallback", "compare"])
    mode.add_argument(
        "--research",
        action="store_true",
        help="Seal both tools, all policies and real triggers",
    )
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_]+", args.run):
        ap.error("Use a new alphanumeric run name")
    if (args.reject or args.second or args.research) and args.strategy != "B0":
        ap.error(
            "A, B and C are separate experiments. Use --research to record them together."
        )
    if (args.second or args.research) and args.tool != "X":
        ap.error("Dual runs start with X")
    root = R / "deploy" / args.run
    if args.worker:
        run(args, root)
    else:
        if not all((args.scene, args.local, args.cameras, args.query)):
            ap.error("Supply --scene, --local, --cameras, --query RGB directory")
        launch(args, root)


if __name__ == "__main__":
    main()
