"""Build the offline Phase XVII inspection pack from sealed pixels and public scores."""

import csv
import json
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts.phase12.runtime import sha, write
from scripts.phase17.paths import NEW, PRIMARY, R, inputs
from scripts.phase17.portable import BATCHES, E, batch_data, load, validate_batch
from scripts.phase17.visual import X, Y, digest, masks

NAMES = {
    "dev": "大厅 · 旧开发",
    "confirm": "大厅 · 旧确认",
    "icl": "ICL 客厅 · 旧确认",
    "room17": "Van Gogh · 新房间",
    "route17": "ICL 客厅 · 新路线",
}
PIXELS = {
    "dev": "hall_dev",
    "confirm": "hall_confirm",
    "icl": "icl_old",
    "room17": "room17",
    "route17": "route17",
}
OFF = np.arange(-3, 4)
CANDIDATE_FIELDS = (
    "g",
    "rank",
    "status",
    "matches",
    "depth",
    "ransac_inliers",
    "inliers",
    "inlier_fraction",
    "median_px",
    "similarity",
    "estimate_c2w",
)
PLAN_FIELDS = ("B0", "V-held", "B/V-held")


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def webp(path, data):
    Image.fromarray(data).save(path, lossless=True, quality=80, method=2)


def maps(common, held, arr):
    image = np.empty((480, 640, 3), dtype=np.uint8)
    image[:] = (26, 39, 52)
    image[
        (Y[common, None, None] + OFF[None, :, None]),
        (X[common, None, None] + OFF[None, None, :]),
    ] = (244, 161, 86)
    image[
        (Y[held, None, None] + OFF[None, :, None]),
        (X[held, None, None] + OFF[None, None, :]),
    ] = (70, 202, 174)
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    if held.any():
        intensity = np.rint(np.clip(arr[held] / np.sqrt(2), 0, 1) * 255).astype(
            np.uint8
        )
        colors = cv2.applyColorMap(intensity[:, None], cv2.COLORMAP_MAGMA)[:, 0, ::-1]
        dark[
            (Y[held, None, None] + OFF[None, :, None]),
            (X[held, None, None] + OFF[None, None, :]),
        ] = colors[:, None, None, :]
    return image, dark


def render_dir(batch, tag):
    prefix = tag.rsplit("_", 1)[0]
    if batch in NEW:
        return R / "deploy" / f"{batch}_{prefix}_001/visual/blind"
    return R / "visual_001" / batch / (prefix if batch == "icl" else "hall") / "blind"


def aw_data(batch):
    path = E / "scene" / (PIXELS[batch] + "_pixels.csv")
    with path.open(newline="") as f:
        return {
            r["id"]: {
                k: int(r[k])
                for k in ("w_valid", "a_valid", "shared", "q5_good", "q20_good")
            }
            for r in csv.DictReader(f)
        }


def tag_queries(batch, bank, labels):
    allowed = {PRIMARY: sorted(bank["groups"][PRIMARY])}
    if batch == "icl":
        for tag in ("NetVLAD_V00_X", "NetVLAD_V11_X"):
            allowed[tag] = sorted(bank["groups"][tag])
    if batch == "route17":
        for tag in ("AlexNet_V00_SIFT", "AlexNet_V11_SIFT", "NetVLAD_V11_SIFT"):
            allowed[tag] = sorted(
                q
                for q, result in labels["results"][tag].items()
                if result["methods"]["B0"]
                and result["methods"]["B0"]["severe"]
                and sum(r["status"] == "SOLVED" for r in bank["groups"][tag][q]["five"])
                == 1
            )
    return allowed


def produce(out, checks):
    cv2.setNumThreads(1)
    start = perf_counter()
    out.mkdir(exist_ok=True)
    checks.mkdir(exist_ok=True)
    asset_root = out / "assets"
    asset_root.mkdir()
    pulse = {
        "queries": 0,
        "primary_queries": 0,
        "candidate_rows": 0,
        "rendered": 0,
        "scope_masks": 0,
        "zero_solve_frames": 0,
        "batches": {},
    }
    view = {"batches": {}, "presets": []}
    tau = load(E / "tau.json")["tau"]
    for batch in BATCHES:
        bank, labels = batch_data(batch)
        validation = validate_batch(batch, bank, labels, tau)
        paths = inputs(batch)
        truth_pixels = aw_data(batch)
        case_tags = tag_queries(batch, bank, labels)
        view["batches"][batch] = {"label": NAMES[batch], "tags": {}}
        summary = pulse["batches"][batch] = {
            "condition_counts": {},
            "public_blind": sha(E / "blind" / f"{batch}.json.gz"),
            "public_truth": sha(E / "truth" / f"{batch}.json.gz"),
        }
        batch_root = asset_root / batch
        batch_root.mkdir()
        for tag, queries in case_tags.items():
            source = render_dir(batch, tag)
            target = batch_root / tag
            target.mkdir()
            frames = view["batches"][batch]["tags"][tag] = {}
            summary["condition_counts"][tag] = len(queries)
            for q in queries:
                pulse["queries"] += 1
                pulse["primary_queries"] += tag == PRIMARY
                frame = bank["groups"][tag][q]
                result = validation[tag][q]
                origin = paths["query"] / "rgb" / (q + ".png")
                query = batch_root / (q + ".png")
                if not query.exists():
                    if sha(origin) != bank["queries"][q]:
                        raise ValueError(f"Changed original query {batch}/{q}")
                    query.write_bytes(origin.read_bytes())
                solved = [p for p in frame["five"] if p["status"] == "SOLVED"]
                pulse["zero_solve_frames"] += not solved
                recordings = {}
                for p in solved:
                    with np.load(
                        source / f"{p['render_id']}.npz", allow_pickle=False
                    ) as data:
                        a = {
                            k: data[k]
                            for k in ("rgb", "z", "safe", "clear", "unused", "distance")
                        }
                    seal = p["render"][0]
                    if any(
                        digest(a[k]) != seal[d]
                        for k, d in (
                            ("rgb", "rgb"),
                            ("z", "z"),
                            ("distance", "dist"),
                            ("clear", "fit"),
                            ("unused", "unused"),
                        )
                    ):
                        raise ValueError(
                            f"Changed candidate pixels/masks {batch}/{q}/{p['rank']}"
                        )
                    recordings[p["rank"]] = a
                scopes = masks(list(recordings.values())) if solved else {}
                common = scopes.get("V-common")
                held = scopes.get("V-held")
                mask_path = None
                candidates = []
                for p in frame["five"]:
                    rank = p["rank"]
                    item = {k: p.get(k) for k in CANDIDATE_FIELDS}
                    item["truth"] = result["candidates"][rank - 1]
                    item["b0"] = frame["plans"]["B0"]["rank"] == rank
                    item["winner"] = frame["plans"]["V-held"]["rank"] == rank
                    pulse["candidate_rows"] += 1
                    if rank in recordings:
                        i = next(i for i, a in enumerate(solved) if a["rank"] == rank)
                        scores = frame["A"][0]["scores"]
                        v = {k: scores[k][i] for k in ("V-common", "V-held", "V-base")}
                        for k, array in (("V-common", common), ("V-held", held)):
                            n = int(array.sum())
                            cells = len(
                                set((X[array] // 160 + 4 * (Y[array] // 120)).tolist())
                            )
                            if (digest(array), n, cells) != (
                                v[k]["mask"],
                                v[k]["n"],
                                v[k]["cells"],
                            ):
                                raise ValueError(
                                    f"Support differs ({batch}, {tag}, {q}, {rank}, {k})"
                                )
                            if v[k]["d"] is not None:
                                np.testing.assert_equal(
                                    np.median(recordings[rank]["distance"][array]),
                                    v[k]["d"],
                                )
                        mask_image, heat = maps(
                            common, held, recordings[rank]["distance"]
                        )
                        if mask_path is None:
                            mask_path = target / (q + "_mask.webp")
                            webp(mask_path, mask_image)
                            pulse["scope_masks"] += 1
                        rendered = target / f"{q}_{rank}.webp"
                        error = target / f"{q}_{rank}_error.webp"
                        webp(rendered, recordings[rank]["rgb"])
                        webp(error, heat)
                        item.update(
                            rgb=rendered.relative_to(out).as_posix(),
                            heat=error.relative_to(out).as_posix(),
                            scores=v,
                            visibility={
                                "pixels": p["render"][0]["pixels"],
                                "depth_edges": p["render"][0]["boundary"],
                            },
                        )
                        pulse["rendered"] += 1
                    candidates.append(item)
                frames[q] = {
                    "image": query.relative_to(out).as_posix(),
                    "candidates": candidates,
                    "mask": mask_path.relative_to(out).as_posix()
                    if mask_path
                    else None,
                    "plans": {
                        k: {**frame["plans"][k], "truth": result["methods"][k]}
                        for k in PLAN_FIELDS
                    },
                    "aw": truth_pixels[q],
                    "segment": q.split("_")[0],
                }
        if set(view["batches"][batch]["tags"][PRIMARY]) != set(bank["queries"]):
            raise ValueError(f"Incorrect query coverage {batch}")
        print(batch, summary["condition_counts"], flush=True)
    view["presets"] = [
        ["confirm", PRIMARY, "new2_01_h018", "大厅 · 内点数反例"],
        ["icl", PRIMARY, "confirm1_08_h018", "旧 ICL · 错解拦截"],
        ["icl", "NetVLAD_V11_X", "confirm3_08_h018", "旧 ICL · 180° 错解"],
        ["room17", PRIMARY, "new1_00_h018", "新房 · 证据不足"],
        ["route17", PRIMARY, "new2_00_h018", "新路线 · A 首交空"],
        ["route17", "AlexNet_V11_SIFT", "new3_05_h018", "新路线 · SIFT 严重单解"],
    ]
    (out / "data.js").write_text(
        "window.PHASE17 = "
        + json.dumps(view, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    pulse["data_js_sha256"] = sha(out / "data.js")
    pulse["elapsed_s"] = perf_counter() - start
    write(checks / "integrity.json", pulse)
    print({k: v for k, v in pulse.items() if k != "batches"}, flush=True)


if __name__ == "__main__":
    produce(R / "inspector_001", R / "inspector_checks")
