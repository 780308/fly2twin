"""Paths, receipts, and error handling shared by the isolated Isaac Kit entry points."""
import asyncio
import hashlib
import json
from pathlib import Path
import traceback

import omni.kit.app

OUTPUT = Path("/execution")
ROOT = OUTPUT / "s20_patrol_scene.usdc"


def get_json(path):
    return json.loads(path.read_text())


def put_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(result, detail):
    if not result:
        raise RuntimeError(detail)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_kit_task(task, stage_name):
    async def finish():
        app = omni.kit.app.get_app()
        try:
            await app.next_update_async()
            result = task()
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            (OUTPUT / f"{stage_name}_exception.txt").write_text(traceback.format_exc())
            traceback.print_exc()
            app.post_quit(1)
        else:
            app.post_quit(0)

    asyncio.ensure_future(finish())
