"""Compare real rendered RGB at the same requested camera, preserving every requested ID."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .record import write_json
from .render import fingerprint, read_view_json, read_views


def frame_rgb(path, size):
    with Image.open(path) as im:
        if im.mode != "RGB" or im.size != size:
            raise ValueError(f"{path} does not match the requested RGB size {size}")
        return np.asarray(im).copy()


def parse_references(values):
    paths = {}
    for value in values:
        label, location = value.split("=", maxsplit=1)
        if not label or label in paths or label == "C" or not location:
            raise ValueError(f"invalid or duplicate reference {label!r}")
        paths[label] = Path(location)
    return paths


def compare(args):
    frames = read_views(args.views)
    manifest = read_view_json(args.c / "render_manifest.json")
    c_rows = {row["id"]: row for row in manifest["frames"]}
    reference_roots = parse_references(args.reference)
    reference_views = parse_references(args.reference_views)
    if not reference_roots or not reference_views.keys() <= reference_roots.keys():
        raise ValueError("supply at least one reference and label view ledgers with a matching reference name")
    reference_rows = {label: {row["id"]: row for row in read_views(path)} for label, path in reference_views.items()}
    selected = set(args.contact_id)
    montage = {}
    observations = []
    for frame in frames:
        name = frame["id"]
        result = {"id": name, "tick": frame.get("tick"), "timestamp_s": frame.get("timestamp_s"), "pairs": {}}
        size = frame["width"], frame["height"]
        c_rgb = None
        try:
            row = c_rows[name]
            if row["status"] != "PASS":
                raise ValueError(f"C status {row['status']}")
            for key in ("c2w", "K", "width", "height", "tick", "timestamp_s"):
                if key in frame and frame[key] != row.get(key):
                    raise ValueError(f"C has a different {key}")
            c_path = args.c / row["image"]
            if fingerprint(c_path)["sha256"] != row["sha256"]:
                raise ValueError("C frame checksum mismatch")
            c_rgb = frame_rgb(c_path, size)
        except (KeyError, OSError, ValueError) as exc:
            result["error_c"] = f"{type(exc).__name__}: {exc}"
        variants = {}
        for label, root in reference_roots.items():
            if c_rgb is None:
                result["pairs"][label] = {"state": "NO_C"}
                continue
            candidate = root / f"{name}.png"
            try:
                if label in reference_rows:
                    ref_frame = reference_rows[label][name]
                    for key in ("c2w", "K", "width", "height", "tick", "timestamp_s"):
                        if key in frame and frame[key] != ref_frame.get(key):
                            raise ValueError(f"{label} has a different {key}")
                ref = frame_rgb(candidate, size)
                delta = c_rgb.astype(np.int16) - ref
                result["pairs"][label] = {"state": "PASS", "reference": fingerprint(candidate),
                                         "mae_rgb_dn": float(np.abs(delta).mean()),
                                         "different_pixels": int(np.count_nonzero(np.any(delta != 0, axis=2))),
                                         "total_pixels": int(np.prod(size))}
                variants[label] = ref
            except (KeyError, OSError, ValueError) as exc:
                result["pairs"][label] = {"state": "NO_REFERENCE", "error": f"{type(exc).__name__}: {exc}"}
        if name in selected and c_rgb is not None:
            montage[name] = (size, variants | {"C": c_rgb})
        observations.append(result)
    summary = {}
    for label in reference_roots:
        values = [r["pairs"][label]["mae_rgb_dn"] for r in observations if r["pairs"][label]["state"] == "PASS"]
        summary[label] = {"requested_frames": len(frames), "valid_pairs": len(values),
                          "mean_frame_mae_rgb_dn": float(np.mean(values)) if values else None}
    state = "PASS" if all(row["valid_pairs"] == len(frames) for row in summary.values()) else "PARTIAL"
    write_json(args.report, {"state": state, "comparison": "paired appearance difference in digital numbers",
                             "views": fingerprint(args.views), "C_manifest": fingerprint(args.c / "render_manifest.json"),
                             "references": {label: {"frames_root": str(root.resolve()),
                                                     "views": fingerprint(reference_views[label])
                                                     if label in reference_views else None}
                                            for label, root in reference_roots.items()},
                             "summary": summary, "frames": observations})
    if args.contact is not None and montage:
        make_contact(montage, list(reference_roots) + ["C"], args.contact)
    return 0 if state == "PASS" else 2


def make_contact(montage, labels, output):
    thumb_width = 320
    spacing = 8
    heading = 26
    heights = [max(1, round(thumb_width * size[1] / size[0])) for size, _ in montage.values()]
    canvas = Image.new("RGB", (len(labels) * (thumb_width + spacing) + spacing,
                               sum(height + heading + spacing for height in heights) + spacing), "white")
    draw = ImageDraw.Draw(canvas)
    top = spacing
    for (name, (_, images)), height in zip(montage.items(), heights, strict=True):
        for col, label in enumerate(labels):
            x = spacing + col * (thumb_width + spacing)
            available = label in images
            draw.text((x, top), f"{name}  {label}" + ("  (missing)" if not available else ""),
                      fill="#171717", font=ImageFont.load_default(size=16))
            if available:
                canvas.paste(Image.fromarray(images[label]).resize((thumb_width, height), Image.Resampling.LANCZOS),
                             (x, top + heading))
        top += height + heading + spacing
    canvas.save(output, format="PNG", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--c", type=Path, required=True)
    parser.add_argument("--reference", action="append", metavar="LABEL=DIR_WITH_PNGS", default=[])
    parser.add_argument("--reference-views", action="append", metavar="LABEL=VIEWS_JSON", default=[],
                        help="verify the source camera, size and timestamps against this reference ledger")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--contact", type=Path)
    parser.add_argument("--contact-id", action="append", default=[])
    return compare(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
