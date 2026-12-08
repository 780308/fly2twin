"""Hold the shared project GPU flock in the process performing the updates."""
import argparse
from datetime import datetime, timezone
import fcntl
import math
from pathlib import Path
import signal
import sys
from threading import Event, Thread
import time

from recon.io.common import digest, dump
from train_windsor import M7, PHASE, RESOURCE, train


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if run.parent != PHASE or not run.name.startswith("w"):
        parser.error("Use a fresh Windsor run within the Phase IV work root")
    run.mkdir()
    signal.signal(signal.SIGTERM, interrupted)
    gpu = RESOURCE.GPU
    with gpu.LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        first = RESOURCE.wait_for_gpu(run, run, "train")
        reserve = math.ceil(first["free_mib"]*gpu.RESERVE_FRACTION)
        started_unix = time.time()
        clock = time.monotonic()
        stop = Event()
        samples = [first]
        thermal_failure = []

        def monitor():
            while not stop.is_set():
                try:
                    current = gpu.gpu_status()
                    samples.append(current)
                    seconds = time.monotonic()-clock
                    gpu.append(run / "train-gpu.jsonl", dict(seconds=seconds, **current))
                    if current["free_mib"] < reserve or current["temperature_c"] > 78:
                        raise RuntimeError(f"GPU resource limit at {seconds:.2f}s: {current}")
                except Exception as exc:
                    thermal_failure.append(str(exc))
                    signal.raise_signal(signal.SIGINT)
                    return
                stop.wait(.4)

        thread = Thread(target=monitor, name="Windsor read-only GPU sampler")
        thread.start()
        code, failure = 0, None
        try:
            print(f"Train under process-owned GPU flock: {first}", flush=True)
            train(run, M7, 512, 43, save_intermediate=True)
        except BaseException as exc:
            code = exc.code if isinstance(exc, SystemExit) else 130 if isinstance(exc, KeyboardInterrupt) else 1
            failure = str(exc) or type(exc).__name__
            raise
        finally:
            stop.set()
            thread.join()
            finished_unix = time.time()
            dump(run / "train-resource.json", dict(run=run.name, stage="train", argv=[sys.executable, *sys.argv],
                 exit_code=code, failure="; ".join(thermal_failure) or failure, gpu_admission=first,
                 reserve_mib=reserve, minimum_free_mib=min(r["free_mib"] for r in samples),
                 maximum_temperature_c=max(r["temperature_c"] for r in samples),
                 wall_seconds=time.monotonic()-clock, started_unix=started_unix, ended_unix=finished_unix,
                 samples=len(samples), wrapper_sha256=digest(Path(__file__)),
                 lock_owner="same PID as optimizer", lock_file=str(gpu.LOCK)))


if __name__ == "__main__":
    main()
