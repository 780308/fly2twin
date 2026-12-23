"""Blocking file-based RGB observation witness for the isolated CPU PhysX dry run."""

from hashlib import sha256
import json
import os
from pathlib import Path
import time


TICKS = (412, 440)


def atomic_json(path, value):
    data = (json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode()
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as stream:
        stream.write(data)
    temp.replace(path)
    return sha256(data).hexdigest()


def wait_for(path, timeout_s):
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return path.read_bytes()
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No file receipt at {path.name} after {timeout_s} s")
            time.sleep(0.005)


def log_event(output, event):
    with (output / "synchronous_sensor.jsonl").open("a") as stream:
        stream.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")


def before_step(patrol):
    log_event(patrol.output, {"event": "next_solver_begin", "tick": patrol.tick + 1,
                              "monotonic_ns": time.monotonic_ns()})


def observe(patrol, root=Path("/vr_requests"), responses=Path("/vr_responses")):
    tick = patrol.tick
    if tick in (413, 441):
        log_event(patrol.output, {"event": "next_solver_result", "tick": tick,
                                  "monotonic_ns": time.monotonic_ns()})
        return
    if tick not in TICKS:
        return
    frame_id = f"t{tick:04d}"
    nonce = os.environ["PHASE13_VR_NONCE"]
    request = {"nonce": nonce, "id": frame_id, "tick": tick, "t_s": tick * patrol.dt,
               "base_xyzw": patrol.rigid_poses["Base"]}
    started_ns = time.monotonic_ns()
    request_sha = atomic_json(root / f"{frame_id}.json", request)
    log_event(patrol.output, {"event": "requested", "tick": tick, "monotonic_ns": started_ns,
                              "request_sha256": request_sha, "base_xyzw": request["base_xyzw"]})
    try:
        receipt_raw = wait_for(responses / f"{frame_id}.json", 4.0)
        receipt = json.loads(receipt_raw)
        relative = f"frames/{frame_id}.png"
        expected = {"nonce": nonce, "id": frame_id, "tick": tick, "image": relative, "request_sha256": request_sha}
        if any(receipt.get(key) != value for key, value in expected.items()) or receipt.get("status") != "PASS":
            raise ValueError(f"Invalid VR-Robo receipt for tick {tick}")
        rgb_digest = sha256((responses / relative).read_bytes()).hexdigest()
        if receipt.get("sha256") != rgb_digest or patrol.tick != tick:
            raise ValueError(f"Image digest or physical tick changed while waiting at {tick}")
    except Exception as exc:
        log_event(patrol.output, {"event": "observation_failed", "tick": tick, "error": str(exc),
                                  "monotonic_ns": time.monotonic_ns()})
        raise
    finished_ns = time.monotonic_ns()
    log_event(patrol.output, {"event": "received", "tick": tick, "tick_after_wait": patrol.tick,
                              "request_sha256": request_sha, "receipt_sha256": sha256(receipt_raw).hexdigest(),
                              "image_sha256": rgb_digest,
                              "wait_s": (finished_ns - started_ns) * 1e-9, "monotonic_ns": finished_ns})
