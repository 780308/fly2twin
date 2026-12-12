"""Cold readback of the positive control and three TUM particle hypotheses."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scripts.phase10.training.inputs import RUN, TRAINING, read, digest


def array(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def assess(folder):
    probe = read(folder / "probe_receipt.json")
    result = dict(path=str(folder), count=probe["particle_count"], model=probe["source_ply_sha256"],
                  image_id=(folder / "image_id.txt").read_text().strip(), cameras={})
    assert result["model"] == digest(TRAINING / "H1-seed42/model_005000/export/gaussians.ply")
    for frame in [29, 70, 78]:
        name = f"extra_{frame:03d}"
        with np.load(TRAINING / f"H1-seed42/dev_005000/extra/{frame:03d}.npz") as data:
            ref = data["rgb"].astype(float)
        if ref.max() < 2:
            ref *= 255
        # Average each block of four original sRGB samples on the common 320x240 grid.
        truth = ref.reshape(240, 2, 320, 2, 3).mean((1, 3))
        on, off = [array(folder / f"{name}_{action}.png") for action in ("on", "off")]
        active = np.max(abs(on-off), axis=-1) > 12
        def psnr(a):
            return float(10 * np.log10(255**2 / np.mean((truth-a)**2)))
        record = dict(changed_pixels=int(active.sum()), pixels=active.size,
                      active_fraction=float(active.mean()), pct_pass=bool(active.mean() >= .15),
                      reference_psnr_on=psnr(on), reference_psnr_off=psnr(off),
                      correlation=(float(np.corrcoef(truth[active].ravel(),on[active].ravel())[0,1])
                                   if active.sum()>10 else None))
        result["cameras"][name] = record
    result["all_views_clear_numeric_gate"] = all(c["pct_pass"] for c in result["cameras"].values())
    return result


if __name__ == "__main__":
    display = RUN / "display"
    target = RUN / "evidence/particle_fields.json"
    target.parent.mkdir(exist_ok=True)
    probes = {name:assess(display / name) for name in ("tum_single_001", "tum_four_001", "tum_resident_002")}
    assert len({item["model"] for item in probes.values()})==1
    assert len({item["image_id"] for item in probes.values()})==1
    doc = {
        "status": "REVIEW" if any(item["all_views_clear_numeric_gate"] for item in probes.values()) else "BLOCKED",
        "criterion": "Every pose, >12/255 max-channel delta at >=15% of pixels, structure corroborated by PLY and motion occlusion.",
        "positive_control": read(RUN / "audit/official_flowers_view0_independent.json"),
        "source": "https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html",
        "runtime": "Isaac Sim 6.0.0, active viewport, RealTimePathTracing, calibrated cameras",
        "asset": "H1 5k, SH3, same complete PLY across all tests. No test of final H2 particle visibility.",
        "hypotheses": ["one field", "split across four prims without pruning", "four prims kept visible, 18s at each pose"],
        "interruption": "tum_resident_001 stopped after negative controls; identical repeat tum_resident_002",
        "runs": probes
    }
    target.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(doc["status"], [[v["changed_pixels"] for v in item["cameras"].values()] for item in probes.values()])
