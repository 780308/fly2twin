"""Apply the baked display colors, preserving the independently measured collision mesh."""
import json
from pathlib import Path
import sys
import numpy as np
from pxr import Usd, UsdGeom, Vt

from survey_package import prepare, sha


def apply(base, arrays, output):
    prepare(base, base / "survey_film.json", output)
    layer = output / "survey_visual.usdc"
    stage = Usd.Stage.Open(str(layer))
    surface = UsdGeom.Mesh.Get(stage, "/World/RealRoom/Surface")
    with np.load(arrays) as data:
        if not np.array_equal(surface.GetPointsAttr().Get(), data["positions"]):
            raise ValueError("Vertex order differs from measured surface")
        colors = data["linear"]
        surface.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(colors))
    stage.GetRootLayer().Save()
    del stage, surface
    reopened = Usd.Stage.Open(str(layer))
    if not np.array_equal(UsdGeom.Mesh.Get(reopened, "/World/RealRoom/Surface").GetDisplayColorPrimvar().Get(), colors):
        raise RuntimeError("Native display colors did not persist")
    receipt = output / "package_receipt.json"
    manifest = json.loads(receipt.read_text())
    manifest["sha256"][layer.name] = sha(layer)
    manifest["visual"] = "T3 two-view colors on measured TSDF surface"
    manifest["baked_color_array_sha256"] = sha(arrays)
    receipt.write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    apply(*map(Path, sys.argv[1:]))
