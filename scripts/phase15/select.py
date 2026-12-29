"""Authorize shared scouts, sandbox the selectors, and seal their assignments."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter

from scripts.phase12.runtime import now, read, sha, write


REPO = Path(__file__).resolve().parents[2]
SOURCES = [
    "scripts/phase12/runtime.py", "scripts/phase14/guided.py", "scripts/phase15/select_features.py",
    "scripts/phase15/select_worker.py",
]
REPLAY_PRODUCTS = (
    "groups.json", "selected_sites.json", "budgets.json", "acquisition_order.json",
    "steps_G36.csv", "steps_T36.csv", "steps_T36_feature_off.csv", "predictions.csv", "predictions.npz",
)
VALID_ID = re.compile(r"^[A-Za-z0-9_-]+$")
THREADS = {
    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "PYTHONPATH": "/app",
}


def by_site(build):
    sites = {}
    required = ("id", "site", "stratum", "c2w", "height_m", "base_xy_m")
    for row in build["frames"]:
        if (not all(name in row for name in required) or not VALID_ID.fullmatch(row["id"])
                or not VALID_ID.fullmatch(row["site"])):
            raise ValueError("Malformed candidate station")
        level = {1.4: "high", .18: "low"}[row["height_m"]]
        site = sites.setdefault(row["site"], {"site": row["site"], "stratum": row["stratum"]})
        if level in site or row["stratum"] != site["stratum"]:
            raise ValueError("Duplicate height or mixed stratum")
        site[level] = {key: row[key] for key in ("id", "c2w", "height_m", "base_xy_m")}
    ordered = list(sites.values())
    if (len(ordered) != 362 or list(sites) != sorted(sites)
            or len({row["id"] for row in build["frames"]}) != 724):
        raise ValueError("Expected 362 ordered independently paired positions")
    for site in ordered:
        if "high" not in site or "low" not in site:
            raise ValueError(f"Missing paired height: {site['site']}")
        high, low = site["high"], site["low"]
        if high["base_xy_m"] != low["base_xy_m"] or high["c2w"][:2] != low["c2w"][:2]:
            raise ValueError(f"Paired heights must share horizontal camera and base pose: {site['site']}")
    return ordered


def scope(build, floor_z, historical, scout_list, *, calibrate):
    content = read(build)
    sites = by_site(content)
    high = {site["high"]["id"]: site["high"] for site in sites}
    ids = {row["id"]: row for row in content["frames"]}
    metadata = {key: content[key] for key in ("K", "width", "height")}
    if historical:
        groups = read(historical)
        old = [key for key in groups["M36"] if ids[key]["height_m"] == 1.4]
        if len(old) != 326 or old != sorted(old):
            raise ValueError("Historical M36 high pool must be ordered with 326 sites")
        pilots = [old[round(i * 325 / 71)] for i in range(72)]
        if not calibrate:
            metadata["fixed_m36_sites"] = [ids[key]["site"] for key in groups["M36"]
                                           if ids[key]["height_m"] == .18]
    else:
        pilots = read(scout_list)["scouts"]
    if len(set(pilots)) != 72 or len(pilots) != 72 or pilots != sorted(pilots) or not set(pilots) <= high.keys():
        raise ValueError("Expected 72 unique ordered high-station scout IDs")
    metadata["scouts"] = [high[key] for key in pilots]
    if not calibrate:
        metadata.update(sites=sites, floor_z=floor_z)
    return metadata, sites


def committed_protocol(protocol):
    path = protocol.resolve(strict=True)
    local = path.relative_to(REPO).as_posix()
    if local != "study/phase15/protocol.md":
        raise ValueError("Formal selection requires study/phase15/protocol.md")
    contents = subprocess.check_output(("git", "show", "HEAD:" + local), cwd=REPO)
    if contents != path.read_bytes():
        raise ValueError("The development protocol must match its committed version")
    version = subprocess.check_output(("git", "log", "-1", "--format=%H", "--", local), cwd=REPO, text=True).strip()
    return {"path": str(path), "commit": version, "sha256": sha(path)}


def approved_inputs(root, metadata):
    expected = {}
    for row in metadata["scouts"]:
        for directory in ("rgb", "depth"):
            relative = Path(directory) / (row["id"] + ".png")
            path = root / relative
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Required approved file must be a regular file inside the pilot root: {path}")
            expected[str(relative)] = path
    return expected


def bubblewrap(mounts, output):
    executable = Path(sys.executable).resolve(strict=True)
    prefix = Path(sys.base_prefix).resolve(strict=True)
    if not executable.is_relative_to(prefix):
        raise ValueError("A self-contained Python executable is required")
    command = [
        "bwrap", "--unshare-all", "--as-pid-1", "--new-session", "--die-with-parent",
        "--clearenv", "--ro-bind", "/usr", "/usr", "--ro-bind", str(prefix), "/opt/python",
        "--dev", "/dev", "--proc", "/proc", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--bind", str(output), "/output", "--chdir", "/app",
    ]
    for source, target in mounts.items():
        command.extend(("--ro-bind", str(source), target))
    for key, val in THREADS.items():
        command.extend(("--setenv", key, val))
    entry = "/opt/python/" + str(executable.relative_to(prefix))
    return command, entry


def audit_trace(trace, expected, entry):
    opened, denied = set(), set()
    running = False
    for line in trace.read_text().splitlines():
        if f'execve("{entry}"' in line:
            running = True
        if not running:
            continue
        if '"/pilots/' not in line and '"/input/' not in line:
            continue
        path = re.search(r'"(/(?:pilots|input)/[^"]+)"', line)
        if path is None:
            raise RuntimeError(f"Unparsed input access: {line}")
        target = path.group(1)
        if re.search(r"= [0-9]+(?:\s|$)", line):
            opened.add(target)
        elif " = -1 " in line:
            denied.add(target)
        else:
            raise RuntimeError(f"Unparsed input-open outcome: {line}")
    if not running or opened != expected or denied:
        raise RuntimeError(f"Worker actual inputs differ: absent={expected - opened}; extra={opened - expected}; denied={denied}")
    return sorted(opened)


def isolated(out, scouts, metadata, mode):
    out.mkdir()
    path = out / "input.json"
    write(path, metadata)
    products = out / "worker"
    products.mkdir()
    mounts = {src: "/pilots/" + rel for rel, src in scouts.items()}
    mounts[path] = "/input/build.json"
    mounts.update({REPO / name: "/app/" + name for name in SOURCES})
    command, entry = bubblewrap(mounts, products)
    trace = out / "opens.strace"
    audit = {"utc": now(), "mounts_read_only": {str(k): v for k, v in mounts.items()},
             "trace": str(trace), "programs_sha256": {name: sha(REPO / name) for name in SOURCES}}
    start = perf_counter()
    arguments = [entry, "-B", "-s", "-m", "scripts.phase15.select_worker", "/input/build.json",
                 "/pilots", "/output", mode]
    audit["command"] = [*command, "--", *arguments]
    with (out / "worker.log").open("wb") as log:
        with subprocess.Popen(
            ["strace", "-f", "-s", "4096", "-e", "trace=open,openat,openat2,execve",
             "-o", str(trace), *audit["command"]],
            stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            audit["supervisor_pid"] = process.pid
            write(out / "audit.json", audit)
            status = process.wait()
    audit.update(returncode=status, elapsed_s=perf_counter() - start)
    write(out / "audit.json", audit)
    if status:
        raise RuntimeError(f"Isolated selector failed. See {out / 'worker.log'}")
    opened = audit_trace(trace, {"/input/build.json", *("/pilots/" + rel for rel in scouts)}, entry)
    worker = read(products / "worker.json")
    if set(worker["scout_sha256"]) != set(scouts):
        raise RuntimeError("Worker input hashes do not identify the same scout bundle")
    audit["actually_opened"] = {
        path: ({"host": str(scouts[path.removeprefix("/pilots/")]),
                "sha256": worker["scout_sha256"][path.removeprefix("/pilots/")]}
               if path.startswith("/pilots/") else {"host": str(out / "input.json"), "sha256": sha(out / "input.json")})
        for path in opened
    }
    write(out / "audit.json", audit)
    return products, worker


def replay_inputs(out, scouts, sites, perturb):
    # Copy only authorized content. The baseline source tree stays untouched and hidden.
    for relative, path in scouts.items():
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    mutations = {}
    if perturb:
        for site in sites:
            for row in (site["high"], site["low"]):
                for medium in ("rgb", "depth"):
                    rel = f"{medium}/{row['id']}.png"
                    if rel not in scouts:
                        dest = out / rel
                        dest.write_bytes(b"Unapproved phase XV perturbation\n" + rel.encode())
                        mutations[rel] = sha(dest)
        for directory in ("query", "gallery", "groundtruth"):
            dest = out / directory / "forbidden.dat"
            dest.parent.mkdir()
            dest.write_bytes(b"Unapproved phase XV perturbation\n")
            mutations[str(dest.relative_to(out))] = sha(dest)
    return mutations


def historical_agreement(products, historical, guide, worker):
    assignments = read(products / "groups.json")
    chosen = read(products / "selected_sites.json")
    source = read(historical)
    if assignments["M36"] != source["M36"]:
        raise RuntimeError("New M36 has drifted from historical ICL manifest")
    report = {"M36_362_order_exact": True, "source_groups_sha256": sha(historical)}
    if guide:
        if assignments["G36"] != read(guide / "groups.json")["G36"]:
            raise RuntimeError("New G36 has drifted from historical ICL manifest")
        original = read(guide / "selection.json")
        depths = {Path(key).stem: value for key, value in worker["scout_sha256"].items() if key.startswith("depth/")}
        if depths != original["scout_depth"]:
            raise RuntimeError("New scouts differ from 72 historical ICL guide depth bytes")
        compare = original["steps"]
        with (products / "steps_G36.csv").open(newline="") as inp:
            actual = list(csv.DictReader(inp))
        if ([row["site"] for row in compare] != chosen["G36"]
                or len(actual) != len(compare)
                or max(abs(float(a["geometry_gain"]) - b["gain"]) for a, b in zip(actual, compare, strict=True)) > 1e-9):
            raise RuntimeError("New G36 step ordering or gains differ from historical ICL guide")
        report.update(G36_362_order_exact=True, G36_36_step_order_exact=True, G36_gains_within_1e_9=True,
                      scout_depth_72_sha_exact=True,
                      guide_sha256={file: sha(guide / file) for file in ("groups.json", "selection.json")})
    return report


def execute(args):
    args.capture = args.capture.resolve(strict=True)
    args.out = args.out.resolve()
    start = perf_counter()
    metadata, sites = scope(args.build, args.floor_z, args.phase14_groups, args.scouts, calibrate=args.calibrate)
    parents = {"build_sha256": sha(args.build), "scout_source_sha256": sha(args.phase14_groups or args.scouts)}
    if not args.calibrate:
        parents["protocol"] = committed_protocol(args.protocol)
    args.out.mkdir(parents=True)
    mode = "calibration" if args.calibrate else "formal"
    scouts = approved_inputs(args.capture, metadata)
    products, worker = isolated(args.out / "primary", scouts, metadata, mode)
    seal = {"mode": mode, "parents": parents, "versions": worker["versions"],
            "settings": worker["settings"], "opened_scout_image_files": len(worker["scout_sha256"]),
            "observations": worker["measurements"]}
    if not args.calibrate:
        if args.phase14_groups:
            seal["legacy"] = historical_agreement(products, args.phase14_groups, args.phase14_guide, worker)
        primary = {name: sha(products / name) for name in REPLAY_PRODUCTS}
        for kind in ("absent", "perturbed"):
            base = args.out / ("replay_" + kind)
            source = base / "host_source"
            mutations = replay_inputs(source, scouts, sites, kind == "perturbed")
            write(base / "mutations.json", mutations)
            replay, repeated = isolated(base / "run", approved_inputs(source, metadata), metadata, mode)
            hashes = {name: sha(replay / name) for name in REPLAY_PRODUCTS}
            if hashes != primary or repeated["scout_sha256"] != worker["scout_sha256"]:
                raise RuntimeError(f"Selection changed when invisible observations were {kind}")
            seal[kind] = {"same_products": True, "same_approved_pixels": True, "mutated_files": len(mutations),
                          "elapsed_s": repeated["elapsed_s"], "audit": str(base / "run/audit.json")}
        for name in REPLAY_PRODUCTS:
            shutil.copyfile(products / name, args.out / name)
        seal["products_sha256"] = primary
    seal.update(worker_elapsed_s=worker["elapsed_s"], peak_rss_kib=worker["peak_rss_kib"],
                total_elapsed_s=perf_counter() - start, sealed_utc=now(),
                scout_image_bytes=sum(path.stat().st_size for path in scouts.values()))
    write(args.out / "seal.json", seal)
    print(json.dumps({key: value for key, value in seal.items() if key != "parents"}, ensure_ascii=False))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "capture", "out"):
        parser.add_argument(name, type=Path)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--phase14-groups", type=Path)
    sources.add_argument("--scouts", type=Path)
    parser.add_argument("--phase14-guide", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--floor-z", type=float, default=0.)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    if not args.calibrate and not args.protocol:
        parser.error("Formal selection requires --protocol pointing to the committed development protocol")
    if args.phase14_guide and (args.calibrate or not args.phase14_groups):
        parser.error("Historical G36 comparison requires a formal ICL run")
    return args


if __name__ == "__main__":
    execute(arguments())
