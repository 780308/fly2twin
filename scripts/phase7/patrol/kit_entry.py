"""CPU-only Kit entry point for standalone or multi-case patrol runs."""
import asyncio
import json
import os
from pathlib import Path
import sys
import traceback

import omni.kit.app

sys.path.insert(0, str(Path(__file__).parent))
from patrol import execute


async def main():
    output = Path("/execution")
    experiment = output / "experiment.json"
    package = Path("/package")
    app = omni.kit.app.get_app()
    status = 1
    try:
        await app.next_update_async()
        cases = os.environ.get("PHASE7_PATROL_CASES", "").split()
        if not cases:
            cases = [case["id"] for case in json.loads(experiment.read_text())["cases"]]
        results = []
        for case_id in cases:
            ticks = []
            def observe(frame):
                ticks.append({"tick": frame.tick, "t_s": frame.t_s, "xyz_m": frame.state["pose"][:3].tolist()})
            hook = observe if os.environ.get("PHASE7_PATROL_CHECK_FRAME_HOOK") == "1" else None
            result = await execute(package, experiment, case_id, output / case_id, on_frame=hook)
            if hook:
                (output / case_id / "solver_usd_frame_hook.json").write_text(json.dumps(ticks, indent=2) + "\n")
            results.append({"case": result["case"], "status": result["status"]})
            print(f"{case_id}: {result['status']} {result['native_metrics']['duration_s']:.3f} simulated seconds",
                  flush=True)
        (output / "status.json").write_text(json.dumps(results, indent=2) + "\n")
        status = int(any(case["status"] != "PASS" for case in results))
    except Exception:
        (output / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    app.post_quit(status)


asyncio.ensure_future(main())
