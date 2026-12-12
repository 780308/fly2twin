"""Run the Phase X recorder inside Isaac Sim 6's tested active-window path."""
import json
import os
from pathlib import Path
import runpy
import traceback

from isaacsim import SimulationApp


def launch():
    output = Path("/execution")
    app = SimulationApp({
        "headless": False, "width": 320, "height": 240, "window_width": 320, "window_height": 240,
        "renderer": "RealTimePathTracing", "multi_gpu": False, "active_gpu": 0, "limit_cpu_threads": 6,
        "disable_viewport_updates": False, "fast_shutdown": True, "enable_crashreporter": False,
        "extra_args": [
            "--/app/exts/registryEnabled=false", "--/app/renderer/skipWhileMinimized=false",
            "--/renderer/asyncInit=false", "--/renderer/gpuEnumeration/glInterop/enabled=false",
            "--/rtx/hydra/supportMultiTickRate=false", "--/rtx/post/aa/op=4", "--/log/file=/execution/engine.log",
        ],
    })
    try:
        import carb
        import omni.usd

        context = omni.usd.get_context()
        if "rtx" not in context.get_attached_hydra_engine_names():
            omni.usd.create_hydra_engine("rtx", context)
        settings = carb.settings.get_settings()
        settings.set("/rtx/sceneDb/textureStreaming/memoryBudget", .05)
        runpy.run_path("/scripts/phase10/film/record.py", run_name="__main__")
        fail = output/"phase10_film_exception.txt"
        receipt = output/("particle_development_capture.json" if os.environ["PHASE10_FILM_MODE"] == "dev" else "capture_receipt.json")
        while app.is_running() and not fail.exists() and not receipt.exists():
            app.update()
        if fail.exists():
            raise RuntimeError(fail.read_text())
        if not receipt.exists():
            raise RuntimeError("Isaac Sim 6 exited before writing the capture receipt")
        if os.environ["PHASE10_FILM_MODE"] == "dev" and not json.loads(receipt.read_text())["passed"]:
            raise RuntimeError("Native field controls did not pass")
    except BaseException:
        (output/"entry6_exception.txt").write_text(traceback.format_exc())
        raise
    finally:
        app.close()


if __name__ == "__main__":
    launch()
