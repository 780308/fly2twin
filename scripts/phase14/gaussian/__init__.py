"""Independent Phase XIV H2 training and signature-compatible C sensor."""

import numpy as np

from scripts.phase12.model_training import END_TRAIN
from scripts.phase12.runtime import read
from .inputs import CALIBRATION, HEIGHT, WIDTH, open_training
from .model import PILOT


def camera_request(K, width, height):
    if (width, height) != (WIDTH, HEIGHT) or not np.array_equal(K, CALIBRATION):
        raise ValueError("C needs the fixed native 640x480 calibration with fx=fy=420")


def sensor(train, build, raw, first, plan):
    """Return the same RGB8/expected-z/alpha call interface as the Phase XIII C sensor."""
    import torch

    from scripts.phase9.visual.render_views import gaussian_renderer

    camera_request(first["K"], first["width"], first["height"])
    near, far = float(plan["near_m"]), float(plan["far_m"])
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        raise ValueError("Invalid common camera clip depths")
    build_survey, _ = open_training(build, raw)
    model = train / "model"
    identity = read(model / "identity.json")
    budget = identity["iteration"]
    requested = PILOT if plan.get("engineering_pilot", False) else END_TRAIN
    if budget != requested or identity["active_sh_degree"] != (1 if budget == PILOT else 3):
        raise ValueError("C model has the wrong endpoint or active SH degree for this render job")
    free, total = torch.cuda.mem_get_info()
    ceiling = min(3000 * 2**20, free - 550 * 2**20)
    if free < 2100 * 2**20:
        raise RuntimeError(f"Insufficient GPU memory to reopen C: {free / 2**20:.1f} MiB free")
    torch.cuda.set_per_process_memory_fraction(ceiling / total)
    renderer, desc = gaussian_renderer(model / "export", build_survey, WIDTH, HEIGHT,
                                       CALIBRATION, near=near, far=far)

    def request(c2w, K, width, height):
        camera_request(K, width, height)
        pose = np.asarray(c2w, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("C sensor requires a finite optical c2w")
        rgb, z, alpha = renderer(pose)
        if (z.shape != (HEIGHT, WIDTH) or alpha.shape != z.shape or rgb.shape != (*z.shape, 3)
                or not all(np.isfinite(array).all() for array in (rgb, z, alpha))):
            raise ValueError("C sensor returned malformed pixels")
        image = np.rint(255 * rgb).astype(np.uint8)
        torch.cuda.synchronize()
        return image, z, alpha

    return request, "gsplat classic SH3 RGB+ED", "alpha-normalized expected optical-axis z in metres", {
        **desc, "iteration": budget, "active_sh_degree": identity["active_sh_degree"],
        "native_K": CALIBRATION.tolist(), "near_m": near, "far_m": far, "engineering_pilot": budget == PILOT,
    }
