"""Time anonymous singleton CPU retrieval on the frozen hall development inputs."""

from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.phase12.runtime import DEFAULT, REPO, fingerprint, read, sha, write
from .transport import dependencies


CODE = REPO / "scripts/phase16"
EVIDENCE = REPO / "study/phase16/evidence"
SEED = 918286
METHODS = ("AlexNet", "NetVLAD")
VARIANTS = ("V00", "V11")
STARTUP_FIELDS = ("script_imports_and_thread_setup_s", "npy_input_load_s", "model_load_s", "gallery_precompute_s")
SAMPLE_FIELDS = ("feature_ms", "dot_ms", "stable_sort_top5_ms", "total_query_ms")


def rgb_arrays(root, ids, png_hashes):
    frames = []
    for camera in ids:
        path = root / "rgb" / f"{camera}.png"
        data = path.read_bytes()
        if sha256(data).hexdigest() != png_hashes[camera]:
            raise ValueError(f"Frozen PNG checksum changed: {path}")
        with Image.open(BytesIO(data)) as image:
            if image.mode != "RGB" or image.size != (640, 480):
                raise ValueError(f"Invalid frozen RGB frame: {path}")
            frames.append(np.asarray(image))
    return np.stack(frames)


def inputs(work, run_root):
    lock = EVIDENCE / "locks"
    inventory = read(lock / "inputs.json")["room_q"]
    roster = read(lock / "development.json")["room"]
    query_root = work / "phase15_task_real2sim/room/prep_001/capture_001/confirm"
    if query_root != Path(inventory["root"]):
        raise ValueError("Expected the historical hall capture used as phase XVI development images")
    query_ids = roster["query"]
    assert len(query_ids) == 40 and all(q.startswith("confirm") and q.endswith("_h018") for q in query_ids)
    query_hashes = {q: inventory["sha256"][f"rgb/{q}.png"] for q in query_ids}

    gallery_root = run_root / "room/gallery_001"
    receipt = read(gallery_root / "receipt.json")
    gallery_ids = receipt["candidate_gallery_ids"]
    assert receipt["status"] == "PASS" and len(gallery_ids) == 96 and gallery_ids == roster["gallery"]
    by_id = {frame["id"]: frame for frame in receipt["frames"]}
    gallery_hashes = {variant: {g: by_id[g]["retrieval_rgb_sha256"][variant] for g in gallery_ids}
                      for variant in VARIANTS}

    rng = np.random.default_rng(SEED)
    query_order = rng.permutation(len(query_ids))
    gallery_order = rng.permutation(len(gallery_ids))
    query = rgb_arrays(query_root, query_ids, query_hashes)[query_order]
    gallery = {variant: rgb_arrays(gallery_root / variant, gallery_ids, gallery_hashes[variant])[gallery_order]
               for variant in VARIANTS}
    provenance = {
        "query_source": str(query_root / "rgb"), "gallery_source": str(gallery_root),
        "query_count": len(query_ids), "reference_count": len(gallery_ids), "anonymous_order_seed": SEED,
        "query_fingerprint": fingerprint(query_hashes), "gallery_fingerprints": {
            variant: fingerprint(values) for variant, values in gallery_hashes.items()},
    }
    return query, gallery, provenance


def sandbox(method, runtime, model, external, out):
    mounts = {Path("/usr"): "/usr", Path("/etc/ld.so.cache"): "/etc/ld.so.cache", runtime: "/opt/python",
              CODE / "singleton_worker.py": "/code/entry.py"}
    if method == "AlexNet":
        model_dst = "/model/hub/checkpoints/" + model.name
        mounts[REPO / "scripts/phase13/blind.py"] = "/code/blind.py"
    else:
        model_dst = "/model/hub/netvlad/" + model.name
        mounts[external / "hloc-src/hloc"] = "/deps/hloc"
        mounts[CODE / "vpr.py"] = "/code/vpr.py"
    mounts[model] = model_dst
    cmd = ["bwrap", "--unshare-all", "--new-session", "--die-with-parent", "--clearenv",
           "--proc", "/proc", "--tmpfs", "/tmp", "--dev", "/dev", "--symlink", "usr/bin", "/bin",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
    for source, destination in mounts.items():
        cmd.extend(("--ro-bind", str(source), destination))
    for filename in ("opens", "time"):
        (out / filename).touch()
        cmd.extend(("--bind", str(out / filename), "/tmp/" + filename))
    env = dict(PATH="/usr/bin:/bin", HOME="/tmp", LC_ALL="C.UTF-8", PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES="", TORCH_HOME="/model", PYTHONPATH="/deps", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="4", OMP_NUM_THREADS="4", NUMEXPR_NUM_THREADS="1")
    for key, value in env.items():
        cmd.extend(("--setenv", key, value))
    cmd.extend(("--chdir", "/code", "--", "strace", "-f", "-qq", "-yy", "-s", "512", "-e",
                "trace=open,openat,socket,connect", "-o", "/tmp/opens", "/usr/bin/time", "-v", "-o",
                "/tmp/time", "/opt/python/bin/python", "-B", "/code/entry.py", method))
    return cmd, model_dst


def run_case(method, variant, runtime, model, external, out, query, gallery):
    out.mkdir()
    command, model_dst = sandbox(method, runtime, model, external, out)
    write(out / "command.json", command)
    result = out / "timings.stream"
    with TemporaryFile(dir=out) as serialized:
        for array in (query, gallery):
            np.save(serialized, array, allow_pickle=False)
        serialized.seek(0)
        input_digest = file_digest(serialized, "sha256").hexdigest()
        with open(f"/proc/self/fd/{serialized.fileno()}", "rb") as stdin, result.open("xb") as stdout, (out / "stderr").open("xb") as stderr:
            started = perf_counter()
            subprocess.run(command, stdin=stdin, stdout=stdout, stderr=stderr, check=True)
            elapsed = perf_counter() - started

    opens = (out / "opens").read_text()
    if model_dst not in opens or "AF_INET" in opens:
        raise ValueError(f"Unexpected model or network accesses: {out / 'opens'}")
    with result.open("rb") as stream:
        setup = np.load(stream, allow_pickle=False)
        latency = np.load(stream, allow_pickle=False)
        if stream.read(1):
            raise ValueError("The timing worker wrote an unexpected trailing payload")
    if setup.shape != (4,) or latency.shape != (40, 4) or setup.dtype != latency.dtype or setup.dtype != np.float64:
        raise ValueError("Invalid timing array dimensions or types")
    if not np.isfinite(setup).all() or not np.isfinite(latency).all() or not (setup > 0).all() or not (latency > 0).all():
        raise ValueError("Missing or invalid measured intervals")
    np.testing.assert_allclose(latency[:, :3].sum(axis=1), latency[:, 3], rtol=0, atol=1e-12)
    metrics = {name: {"mean": float(col.mean()), "p95": float(np.percentile(col, 95, method="linear"))}
               for name, col in zip(SAMPLE_FIELDS, latency.T * 1000, strict=True)}
    record = {"method": method, "gallery": variant, "timed_queries": len(latency), "gallery_images": len(gallery),
              "startup_and_gallery": dict(zip(STARTUP_FIELDS, setup.tolist(), strict=True)),
              "traced_child_wall_s": elapsed, "online": metrics,
              "first_query_ms": dict(zip(SAMPLE_FIELDS, (latency[0] * 1000).tolist(), strict=True)),
              "input_stream_sha256": input_digest, "timing_stream_sha256": sha(result),
              "network_socket_observed": False, "audit_dir": str(out)}
    write(out / "receipt.json", record)
    print(method, variant, metrics, flush=True)
    return record


def main():
    cfg = read(DEFAULT)
    work = (REPO / cfg["work"]).resolve(strict=True)
    runtime = (REPO / cfg["cuda"]).resolve(strict=True)
    run_root = work / "phase16_localization_retrieval"
    out = run_root / "external/latency_001"
    out.mkdir()
    query, gallery, provenance = inputs(work, run_root)
    models = {method: dependencies(method) for method in METHODS}
    cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
               if x.startswith("model name"))
    results = []
    for method in METHODS:
        model, external = models[method]
        for variant in VARIANTS:
            results.append(run_case(method, variant, runtime, model, external, out / f"{method}_{variant}",
                                    query, gallery[variant]))
    report = {
        "status": "PASS", "purpose": "post-hoc timing only", "source": provenance,
        "cpu": cpu, "available_cpu_count": len(os.sched_getaffinity(0)),
        "torch_threads": {"AlexNet": 3, "NetVLAD": 4}, "openblas_threads": 1,
        "gallery_inference_batch": {"AlexNet": 8, "NetVLAD": 1}, "online_query_batch": 1,
        "source_hashes": {str(path.relative_to(REPO)): sha(path) for path in
                          (CODE / "singleton.py", CODE / "singleton_worker.py", CODE / "vpr.py", REPO / "scripts/phase13/blind.py")},
        "checkpoint_hashes": {method: sha(path) for method, (path, _) in models.items()},
        "stats": "mean and linear p95 over each case's 40 individual queries, in milliseconds",
        "startup": "Each case is a new isolated CPU process. The model read and OS page caches were not flushed. The online phase starts after gallery precomputation. Unmodified model loaders are timed separately from imports and NPY input loading.",
        "cases": results,
    }
    write(out / "summary.json", report)
    write(EVIDENCE / "vpr/singleton.json", report)


if __name__ == "__main__":
    main()
