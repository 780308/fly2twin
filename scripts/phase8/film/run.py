"""Isaac application entry point for previews and the native patrol."""
import os
from pathlib import Path
import shutil
import sys

import omni.usd
from pxr import Usd

here = Path(__file__).resolve().parent
scripts = here.parents[1]
sys.path[:0] = [str(here), str(scripts / "phase7"), str(scripts / "phase7" / "patrol"),
                str(scripts / "phase7" / "video")]
# Patrol imports the Phase VI dynamics libraries in their supported order.
from patrol import require
from scene import spawn
from scene_common import OUTPUT, get_json, put_json, run_kit_task, sha256

CONFIG = Path("/film_config.json")
PACKAGE = Path("/package")
STAGE = PACKAGE / os.environ["PHASE8_STAGE"]
MODE = os.environ["PHASE8_MODE"]


async def run():
    config = get_json(CONFIG)
    shutil.copyfile(CONFIG, OUTPUT / "film_config.json")
    context = omni.usd.get_context()
    opened, detail = await context.open_stage_async(str(STAGE))
    require(opened, detail)
    try:
        stage = context.get_stage()
        if MODE == "preview":
            from camera import previews
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                spawn(stage, {"waypoints_xy_m": config["local_lap_xy_m"]},
                      get_json(PACKAGE / "replay.json"), get_json(PACKAGE / "model.json"))
            rows = await previews(stage, config, OUTPUT)
            put_json(OUTPUT / "preview_receipt.json", {
                "stage": STAGE.name, "stage_sha256": sha256(STAGE),
                "classification": "Static preview from the native Isaac Sim 5.0.0 Hydra RTX viewport",
                "overlay": "Original measured collision edges, display-only height offset 0.012 m",
                "shots": rows,
            })
        else:
            from simulation import execute
            await execute(stage, PACKAGE, config, MODE, OUTPUT)
    finally:
        await context.close_stage_async()


run_kit_task(run, "phase8")
