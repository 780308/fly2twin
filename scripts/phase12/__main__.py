"""One configured-server entry for TUM Freiburg1 Room → native Isaac Sim patrol."""
import argparse
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .runtime import DEFAULT, config, fingerprint, now, probe, raw_images, read, write
from .runner import Run
from .stages import build


def allocate(root):
    for i in count(1):
        path = root / f"run_{i:03}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for command in ("preflight", "run", "resume", "verify"):
        p = actions.add_parser(command)
        if command in ("run", "preflight"):
            p.add_argument("--config", type=Path, default=DEFAULT, help="Server paths relative to repository root")
            p.add_argument("--raw", required=True, type=Path, help="Extracted rgbd_dataset_freiburg1_room")
            p.add_argument("--root", required=True, type=Path, help="Parent directory for fresh run_NNN folders")
        else:
            p.add_argument("directory", type=Path, help="Existing run_NNN directory")
        if command in ("run", "resume"):
            p.add_argument("--compare", action="store_true", help="Include the single C1 comparison after C0")
            p.add_argument("--through", help="Stop after this named stage, e.g. train")
    args = parser.parse_args()
    if args.action in ("preflight", "run"):
        cfg = config(args.config)
        raw = args.raw.resolve(strict=True)
        parent = args.root.resolve()
        if parent.is_relative_to(raw):
            parser.error("Choose an output root outside the raw dataset")
        parent.mkdir(exist_ok=True, parents=True)
        if args.action == "preflight":
            with TemporaryDirectory(dir=parent) as tmp:
                inventory = raw_images(raw)
                info = probe(cfg, Path(tmp), raw)
                print(json.dumps({"raw": str(raw), "root": str(parent), "raw_files": len(inventory),
                                  "raw_sha256": fingerprint(inventory), **info}, indent=2))
                return
        directory = allocate(parent)
        write(directory / "run.json", {"run_id": directory.name, "created": now(),
                                       "raw": str(raw), "config": cfg})
    else:
        directory = args.directory.resolve(strict=True)
        manifest = read(directory / "run.json")
        cfg = manifest["config"]
        raw = Path(manifest["raw"]).resolve(strict=True)
    compare = (directory / "compare.json").exists() or getattr(args, "compare", False)
    through = getattr(args, "through", None)
    if through and through not in {s.name for s in build(directory, raw, cfg, compare, enumerate_only=True)}:
        parser.error(f"Unknown stage in this configuration: {through}")
    print(f"Raw data: {raw}\nOutput: {directory}\nRobot: {cfg['robot']}\nCompare C1: {compare}", flush=True)
    Run(directory, cfg, raw, compare, args.action, through).execute()


if __name__ == "__main__":
    main()
