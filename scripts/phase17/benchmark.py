"""Two counterbalanced, cold-process policy trials on seen frames only."""

import argparse
import subprocess
import sys
from statistics import median
from time import perf_counter
import psutil
from scripts.phase12.runtime import read, write, sha, now, files
from .paths import R, E, PRIMARY, inputs
from .recover import expect

POLICIES = {
    "B0": [],
    "B-geo": ["--strategy", "B-geo"],
    "V-base": ["--strategy", "V-base"],
    "V-common": ["--strategy", "V-common"],
    "V-held": ["--strategy", "V-held"],
    "InLoc": ["--strategy", "InLoc"],
    "B/V-held": ["--reject"],
    "C/compare": ["--second", "compare"],
    "C/fallback": ["--second", "fallback"],
}


def cost(folder):
    paths = [p for p in folder.rglob("*") if p.is_file()]
    total = 0
    for p in paths:
        try:
            total += p.stat().st_blocks * 512
        except FileNotFoundError:
            pass
    return total


def run(batch, method, rep):
    name = f"bench_{batch}_{method.replace('/', '_').replace('-', '_')}_{rep:03d}"
    p = inputs(batch)
    dest = R / "deploy" / name
    receipt = R / "benchmark" / (name + ".json")
    if not receipt.exists():
        cmd = [
            str(R / "job"),
            name,
            sys.executable,
            "-B",
            "-m",
            "scripts.phase17.deploy",
            "--run",
            name,
            "--scene",
            str(p["scene"]),
            "--local",
            str(p["local"]),
            "--cameras",
            str(p["cameras"]),
            "--query",
            str(p["query"] / "rgb"),
            "--variant",
            "V11",
            *POLICIES[method],
        ]
        start = perf_counter()
        proc = subprocess.Popen(cmd)
        parent = psutil.Process(proc.pid)
        peak_rss = peak_disk = 0
        missed = count = 0
        while proc.poll() is None:
            try:
                rss = 0
                for child in [parent, *parent.children(recursive=True)]:
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                    except psutil.AccessDenied:
                        missed += 1
                peak_rss = max(peak_rss, rss)
                peak_disk = max(peak_disk, cost(dest))
                count += 1
            except (psutil.NoSuchProcess, FileNotFoundError):
                pass
            try:
                proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode:
            raise RuntimeError((name, proc.returncode))
        write(
            receipt,
            dict(
                seconds=perf_counter() - start,
                samples=count,
                peak_rss_sum=peak_rss,
                max_allocated_disk=peak_disk,
                denied=missed,
                ended=now(),
                launch=sha(dest.with_suffix(".launch.json")),
            ),
        )
    trial = read(receipt)
    launch = read(dest.with_suffix(".launch.json"))
    expect(
        trial["launch"] == sha(dest.with_suffix(".launch.json"))
        and launch["status"] == "complete"
        and files(dest) == launch["products"],
        "benchmark evidence",
    )
    plans = read(R / "old_blind_001" / (batch + ".json"))["decisions"][PRIMARY]
    source = read(
        R
        / "visual_001"
        / batch
        / ("hall" if batch == "dev" else "AlexNet_V11")
        / "features.json"
    )
    out = read(dest / "poses.json")
    expect(len(out) == 40 and set(out) == set(plans), "policy response roster")
    for q, frame in out.items():
        a = plans[q]["plans"][method]
        winning = a["rank"]
        selected = (
            source["AlexNet_V11_" + (a["tool"] or "X")][q]["five"][winning - 1]
            if winning
            else None
        )
        expect(
            frame["pose"] == (selected["estimate_c2w"] if selected else None)
            and frame["final"] == (selected["g"] if selected else None)
            and frame["rejected"] == a["rejected"]
            and frame["score"] == a["d"]
            and frame["threshold"] == a["tau"]
            and frame["reason"] == a["reason"],
            (name, q),
        )
    times = [x["component_s"] for x in out.values()]
    idx = read(dest / "X/match/index.json")
    stage = read(dest / "blind.json")
    return dict(
        name=name,
        batch=batch,
        method=method,
        repetition=rep,
        verified=40,
        **trial,
        cold_s=launch["seconds"],
        inner_s=stage["wall_s"],
        gpu_alloc_mib=idx["peak_mib"],
        gpu_reserved_mib=idx["reserved_mib"],
        components=times,
        median_components_s=median(times),
        p95_components_s=sorted(times)[37],
        gallery_s=read(dest / "gallery/receipt.json")["wall_seconds"],
        final_disk=cost(dest),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", choices=["dev", "icl"])
    args = ap.parse_args()
    methods = (
        list(POLICIES)
        if args.batch == "icl"
        else ["B0", "V-held", "InLoc", "C/compare"]
    )
    rows = []
    for i, ordered in enumerate((methods, methods[::-1]), 1):
        for strategy in ordered:
            rows.append(run(args.batch, strategy, i))
    write(E / "costs" / ("dedicated_" + args.batch + ".json"), rows)
