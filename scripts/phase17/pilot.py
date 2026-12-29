"""Exercise all branches on seen anchors, without fitting partial thresholds."""

from scripts.phase12.runtime import read, write
from .paths import R
from .policy import apply, refuse
from .verify import validate


def main():
    out = R / "pilot_decisions_001"
    out.mkdir()
    n = 0
    for path in sorted((R / "pilot_visual_001").glob("*/*")):
        validate(path)
        features = read(path / "features.json")
        results = apply(features, {})
        for tag, queries in features.items():
            for q, f in queries.items():
                b = results[tag][q]["plans"]["B/V-held"]
                if b["reason"] == "UNCALIBRATED":
                    assert not refuse(f, "V-held", {"V-held": b["d"]})["rejected"]
                    assert refuse(f, "V-held", {"V-held": b["d"] - 1e-10})["rejected"]
                    n += 1
        write(out / (path.parent.name + "_" + path.name + ".json"), results)
    print("Threshold equality and strict excess fixtures:", n)
    assert n > 0


if __name__ == "__main__":
    main()
