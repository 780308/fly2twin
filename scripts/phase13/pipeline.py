"""Compose independent photo builds and explicitly requested extensions of the asset."""
from pathlib import Path

from scripts.phase12.stages import Stage, DRY, build as legacy


def stages(run, raw, cfg, scene, route, split, settings):
    original = {s.name: s for s in legacy(run, raw, cfg, False, enumerate_only=True)}

    def py(name, parents, module, *args, gpu=False, native=False):
        exe = cfg["native_python" if native or gpu else "cpu_python"]
        argv = (exe, "-B", "-u", "-m", "scripts.phase13." + module, *args, "--run", run)
        return Stage(name, parents, argv, gpu)

    if scene == "fr1":
        yield original["survey"]
        yield original["navigation"]
    else:
        yield py("survey", (), "survey", "--scene", scene, "--raw", raw)
        yield py("navigation", ("survey",), "navigation", "--raw", raw, native=True)
    yield original["layout"]
    yield py("A", ("layout", "navigation"), "asset", "A", "--raw", raw)
    if scene == "fr1":
        yield Stage("dry", ("A",), ("bash", DRY, run/"A/scene/scene.usda", "dry", run/"dry"), isaac=True)
        yield py("onboard", ("dry", "A"), "onboard")
    yield py("queries", ("navigation",), "physical", "freeze")
    if route == "A":
        return
    if scene == "icl":
        raise ValueError("ICL has no registered Gaussian arm")
    yield original["seed"]
    yield original["train"]
    yield original["sources"]
    yield py("B", ("layout", "navigation", "sources"), "asset", "B", "--raw", raw)
    if scene == "fr1":
        yield Stage("dry_B", ("B",), ("bash", DRY, run/"B/scene/scene.usda", "dry", run/"dry_B"), isaac=True)
    if scene == "fr1":
        yield py("paired_physics", ("dry", "dry_B", "onboard"), "motion_check")
        for source, parent in (("A","A"),("B","B"),("C","train")):
            yield py("pilot_"+source, ("onboard",parent), "observe", source, "pilot",
                     "--raw", raw, gpu=source=="C")
    for group in ["gallery","dev"]+(["confirm"] if split=="confirm" and scene=="fr3" else []):
        plan = "poses_"+group
        yield py(plan, ("survey","navigation"), "views", "poses", group, "--raw",raw)
        yield py("real_"+group, (plan,), "views", "reference", group, "--raw",raw)
        for source, parent in (("A","A"),("B","B"),("C","train")):
            yield py(group+"_"+source, (plan,parent), "observe", source,group,"--raw",raw,gpu=source=="C")
    if scene == "fr1":
        for source, parent in (("A","A"),("B","B"),("C","train")):
            yield py("motion_"+source, ("paired_physics","onboard",parent), "observe", source, "motion",
                     "--raw", raw, gpu=source=="C")
    for group in ["dev"] + (["confirm"] if split == "confirm" and scene == "fr3" else []):
        inputs = tuple(name for k in ("gallery", group) for name in
                       ("poses_"+k, "real_"+k, k+"_A", k+"_B", k+"_C"))
        yield py("score_"+group, inputs, "evaluation", group,
                 "--examples", str(settings.get("examples", 3)))
