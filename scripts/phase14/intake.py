"""Post-selection range diagnostic on the paired sensor pool. No model or selector takes this as input."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scripts.phase12.runtime import read, sha, write
from .quality import table


def inspect(pool, build, groups, out):
    cv2.setNumThreads(1)
    info = read(pool/"manifest.json")
    if info["input_sha256"] != sha(build):
        raise ValueError("Input roster mismatch")
    inventory = {}
    last = None
    comparisons = []
    for i, row in enumerate(info["frames"]):
        if not all(sha(pool/row[k]) == row["sha256"][k] for k in ("rgb", "depth", "z")):
            raise ValueError("Inconsistent paired observation")
        z = np.load(pool/row["z"], allow_pickle=False)
        d = cv2.imread(str(pool/row["depth"]), -1)
        mask = (z > 0) & np.isfinite(z)
        keep = mask & (z >= .5) & (z <= 6.)
        if not np.array_equal(d > 0, keep) or not np.allclose(d[keep]/5000.,z[keep],rtol=0,atol=.000101):
            raise ValueError("Depth quantization, range or units changed")
        t = dict(id=row["id"], site=row["site"], height_cm=round(row["height_m"]*100),
                 raw=int(mask.sum()), below=int((mask & (z < .5)).sum()), accepted=int(keep.sum()),
                 above=int((z > 6.).sum()), effective=int(((d > 0) & (d < 30000)).sum()),
                 none=int(not keep.any()), min_m=float(z[mask].min()) if mask.any() else None,
                 max_m=float(z[mask].max()) if mask.any() else None,
                 rgb_sha256=row["sha256"]["rgb"], depth_sha256=row["sha256"]["depth"])
        if t["raw"] != t["below"]+t["accepted"]+t["above"] or row["build_valid"] != t["accepted"]:
            raise ValueError(t["id"])
        inventory[row["id"]] = t
        if i % 2:
            if t["site"] != last["site"] or (last["height_cm"], t["height_cm"]) != (140,18):
                raise ValueError("Mismatched pair")
            comparisons.append((t["accepted"]-last["accepted"],last["none"],t["none"]))
        last = t
    if len(inventory) != 724 or len(comparisons) != 362:
        raise ValueError("Unexpected build budget")
    table(out/"sensor.csv",list(inventory.values()))
    counts = {}
    for name, keys in read(groups).items():
        rows = [inventory[k] for k in keys]
        exposure = [r["accepted"] for r in rows]
        if len({r["site"] for r in rows}) != 362:
            raise ValueError(name)
        counts[name] = {k:sum(r[k] for r in rows) for k in ("raw","below","accepted","above","effective","none")}
        counts[name].update(under_half=sum(v < 640*480//2 for v in exposure),
                            accepted_per_image_p10_50_90=np.percentile(exposure,[10,50,90]).tolist())
    output = dict(acquisition=sha(pool/"manifest.json"), by_group=counts, low_minus_high_p10_50_90=
                  np.percentile([r[0] for r in comparisons],[10,50,90]).tolist(),
                  paired_empty=dict(Counter(f"H{h}L{l}" for _, h, l in comparisons)),
                  low_more=sum(r[0] > 0 for r in comparisons), low_less=sum(r[0] < 0 for r in comparisons))
    write(out/"paired_range.json",output)
    print(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("pool","build","groups","out"):
        cli.add_argument(field,type=Path)
    inspect(**vars(cli.parse_args()))
