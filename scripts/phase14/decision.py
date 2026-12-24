"""Evaluate the development gates from the seven registered A arms. No confirmation input."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import write, read, sha
from .counts import REQUIRED, read_rows, assess


def decide(scores, calibration, protocol, optional, out):
    rows = [r for name in REQUIRED for r in read_rows(scores/name/"frames.csv")]
    if {r["split"] for r in rows} != {"dev"}:
        raise ValueError("Development split required")
    result = assess(rows)
    dev = result["arms"]
    m = dev["A_M90"]["18"]
    small = dev["A_M36"]["18"]
    gaps = {k:v-small["q20_by_segment"][k] for k,v in m["q20_by_segment"].items()}
    stable = result["effect"] > result["repeat_noise"]
    gap = (m["q20"]-small["q20"]) >= .02 or max(gaps.values()) >= .05
    if read(calibration)["status"] != "PASS":
        raise ValueError("Sensor calibration not certified")
    write(out/"dev.json",result)
    trigger = dict(protocol=sha(protocol), optional=sha(optional), sensor_check=sha(calibration),
                   inputs={n:sha(scores/n/"frames.csv") for n in REQUIRED},
                   delta=result["effect"], repeat_noise=result["repeat_noise"],
                   M90_M36=m["q20"]-small["q20"], segment_gaps=gaps, stable=stable,
                   E2="GO_AFTER_RESOURCE_CHECK" if stable else "REQUIRES_SUPPORT_REVIEW",
                   explore=bool(stable and gap))
    write(out/"trigger.json",trigger)
    print(trigger)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("scores","calibration","protocol","optional","out"):
        cli.add_argument(field,type=Path)
    decide(**vars(cli.parse_args()))
