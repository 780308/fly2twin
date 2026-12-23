"""Ordered operations and input dependencies of the Freiburg1 Room recipe."""
from dataclasses import dataclass

from .runtime import REPO, read

DRY = REPO / "scripts/phase9/navigation/run.sh"
RECORD = REPO / "scripts/phase10/film/run.sh"


@dataclass(frozen=True)
class Stage:
    name: str
    parents: tuple
    argv: tuple
    gpu: bool = False
    isaac: bool = False


def build(run, raw, cfg, compare, *, enumerate_only=False):
    """Only the two C0 runs are mandatory films. A winning C1 gets the same treatment."""
    def python(name, parents, module, *args, native=False, gpu=False):
        exe = cfg["native_python" if native or gpu else "cpu_python"]
        args = (exe, "-B", "-u", "-m", f"scripts.phase12.{module}", *args, "--run", run, "--raw", raw)
        return Stage(name, parents, args, gpu)

    def capture(variant, source, mode):
        arm = f"{variant}_{source}"
        name = f"{mode}_{arm}"
        plan = run / "cameras"
        if mode == "pilot":
            plan = plan / "pilot"
        command = ("bash", RECORD, run / variant / source / "scene.usda",
                   "production" if mode == "film" else "dev", run / name, plan, arm)
        return Stage(name, (variant, "cameras"), command, True, True)

    def movie(variant, source):
        arm = f"{variant}_{source}"
        yield capture(variant, source, "film")
        parents = ("dry", "layout", "cameras", f"film_{arm}")
        if arm != "C0_RGB":
            parents += ("film_C0_RGB", "audit_C0_RGB")
        yield python(f"audit_{arm}", parents, "film", "audit", arm)
        yield python(f"media_{arm}", (f"audit_{arm}", f"film_{arm}"), "film", "media", arm)

    def native(variant):
        for source in ("RGB", "H2"):
            yield capture(variant, source, "pilot")
        yield python(f"pilot_check_{variant}", (f"pilot_{variant}_RGB", f"pilot_{variant}_H2"),
                     "film", "pilot", variant)
        for source in ("RGB", "H2"):
            yield capture(variant, source, "dev")
        deps = ("dev_C0_RGB", "dev_C0_H2", "cameras")
        if variant == "C1":
            deps += ("score_C0", "dev_C1_RGB", "dev_C1_H2")
        yield python(f"score_{variant}", deps, "film", "score", variant)

    yield python("survey", (), "model", "survey")
    yield python("seed", ("survey",), "model", "seed")
    yield python("train", ("seed",), "model", "train", gpu=True)
    yield python("evaluate", ("train",), "model", "evaluate", gpu=True)
    yield python("navigation", ("survey",), "navigation", native=True)
    yield Stage("dry", ("navigation",),
                ("bash", DRY, run / "navigation/base/tum_patrol.usda", "dry", run / "dry"), isaac=True)
    yield python("layout", ("survey",), "appearance", "layout")
    yield python("sources", ("train", "layout"), "appearance", "sources", gpu=True)
    yield python("cameras", ("survey", "dry", "layout"), "film", "cameras")
    yield python("C0", ("navigation", "sources"), "appearance", "C0")
    yield from native("C0")
    for source in ("RGB", "H2"):
        yield from movie("C0", source)
    yield python("pair", ("media_C0_RGB", "media_C0_H2"), "film", "pair")
    outputs = ["evaluate", "score_C0", "pair"]
    if compare:
        yield python("C1", ("C0",), "appearance", "C1")
        yield from native("C1")
        outputs.extend(("C1", "score_C1"))
        for source in (("RGB", "H2") if enumerate_only else read(run / "score_C1/decision.json")["record"]):
            yield from movie("C1", source)
            outputs.append(f"media_C1_{source}")
    variant = "C1" if compare else "C0"
    yield python("checks", tuple(outputs), "check", variant)
    yield python("delivery", ("checks",), "delivery", variant)


def container_sources(stage):
    """Files mounted as executable code in the Isaac container."""
    if not stage.isaac:
        return []
    roots = ["phase6/dynamics", "phase6/scenes", "phase7/patrol", "phase7/video", "phase8/film"]
    if stage.name in ("dry", "dry_B"):
        roots.append("phase9/navigation")
    else:
        roots.append("phase10/film")
    sources = [REPO / "scripts/phase7/scene_common.py"]
    return sources + [p for root in roots for p in (REPO / "scripts" / root).rglob("*")
                      if p.suffix in (".py", ".kit", ".sh", ".json")]


def stage_inputs(stage, cfg, pre, raw_digest):
    """E.g. a different robot or codec cannot invalidate the H2 training checkpoint."""
    name = stage.name
    deps, software = pre["dependencies"], pre["software"]
    result = {"raw_sha256": raw_digest}
    if stage.isaac:
        result["image"] = pre["image"]
        if stage.gpu:
            result.update({x: deps[x] for x in ("libGLX_nvidia.so.0", "nvoptix.bin")})
    else:
        interpreter = "native_python" if stage.argv[0] == cfg["native_python"] else "cpu_python"
        result[interpreter] = software[interpreter]
        if stage.gpu:
            result["gsplat"] = deps["gsplat_cuda.so"]
    if name == "navigation":
        result["robot_visual"] = deps["robot_visual.usdc"]
    if name in ("navigation", "cameras") or name.startswith("audit_"):
        result["cad"] = deps["cad_parts.npz"]
    if name == "evaluate" or name.startswith("score_"):
        result["lpips"] = deps["alexnet-owt-7be5be79.pth"]
    if name in ("checks", "pair") or name.startswith("media_"):
        result.update({x: software[x] for x in ("ffmpeg", "ffprobe")})
    return result
