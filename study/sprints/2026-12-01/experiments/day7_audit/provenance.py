"""Resolve every registry row to files and recheck original identities when available."""
import argparse
import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def digest(path):
    with path.open("rb") as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_table(path, delimiter=","):
    with path.open() as source:
        return list(csv.DictReader(source, delimiter=delimiter))


def load(path):
    return json.loads(path.read_text())


def expect(path, reference):
    if digest(path) != reference:
        raise ValueError(f"Original input changed: {path}")


def truck_training(root):
    t = root / "train"
    identity = load(t / "identity.json")
    prep = Path(identity["prepared"])
    for file, key in (("cameras.npz", "cameras_sha256"), ("manifest.json", "manifest_sha256"),
                      ("selection.json", "selection_sha256")):
        expect(prep / file, identity[key])
    expect(Path(identity["fuse"]) / "initial.npz", identity["initial_sha256"])
    # Both the adapter hash and the core trainer hash were written by this run.
    source = f"{identity['git']} trainer={identity['trainer_sha256']} adapter={identity['adapter_sha256']}"
    log = next(p for p in [root / "train.log", root / "console.log", root / "export.log"] if p.exists())
    return (t / "config.json", log, t / "identity.json", prep / "manifest.json", t / "final.pt",
            source, "4 original input SHA values verified")


def legacy_training(root):
    t = root / "train"
    identity = load(t / "run_identity.json")
    manifest = root / "input/views.json"
    expect(manifest, identity["input_sha256"])
    fused = root / "geometry" / identity["arm"] / "initial.npz"
    expect(fused, identity["geometry_sha256"])
    sources = " ".join(f"{Path(path).name}={h}" for path, h in identity["source_sha256"].items())
    return (t / "config.json", t / "train.log", t / "run_identity.json", manifest, t / "final.pt",
            sources, "2 original input SHA values verified")


def audit(registry, specs, work, output):
    day = registry.resolve().parents[1]
    repo = day.parents[2]
    def resolve(value):
        if value.startswith("repo:"):
            return day / value[5:]
        if value.startswith("src:"):
            return repo / value[4:]
        if value.startswith("run:"):
            return work / "sprint_20261201" / value[4:]
        return work / value

    records = read_table(registry)
    extra = {row["experiment_id"]: row for row in read_table(specs, "\t")}
    result = []
    for row in records:
        key = row["experiment_id"]
        ev = resolve(row["evidence_path"])
        identity = resolve(row["identity_or_config"])
        if key in extra:
            spec = extra.pop(key)
            locators = [spec[col] for col in ("config", "log_or_record", "code_record", "input", "artifact")]
            paths = [resolve(v) if v not in ("@evidence", "@identity") else
                     {"@evidence": ev, "@identity": identity}[v] for v in locators]
            source, note = spec["source_basis"], spec["scope"]
        elif key.startswith(("H-counter-", "H-s20-")):
            *paths, source, note = legacy_training(identity.parents[1])
        elif identity.name == "identity.json" and identity.parent.name == "train" and row["origin"] == "historical":
            *paths, source, note = truck_training(identity.parents[1])
        else:
            raise ValueError(f"Missing provenance mapping for {key}")
        out = {"experiment_id": key, "status": row["status"], "origin": row["origin"],
               "source_basis": source, "scope": note}
        for name, path in zip(("config", "log_or_record", "code_record", "input", "artifact", "result", "identity"),
                              [*paths, ev, identity], strict=True):
            if not path.is_file():
                raise FileNotFoundError(f"{key} {name}: {path}")
            out[name] = os.path.relpath(path, day)
            out[name + "_sha256"] = digest(path.resolve())
        result.append(out)
    if extra or len(result) != len({r["experiment_id"] for r in result}):
        raise ValueError("Unexpected or duplicate experiment ID")
    with output.open("w", newline="") as target:
        writer = csv.DictWriter(target, result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(f"{len(result)} rows, {digest.cache_info().currsize} distinct files hashed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("specs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.registry, args.specs, args.work.resolve(), args.output)
