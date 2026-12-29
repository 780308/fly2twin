"""Snapshot completed server receipts without copying logs or restricted inputs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from ..portable import sha
from ..tables import csv_bytes


def optional(path):
    return path.read_text().strip() if path.exists() else None


def time(path):
    value = optional(path)
    if value:
        return (
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            .astimezone(timezone.utc)
            .isoformat()
        )


def index(root):
    for group in ("operations", "scene/logs"):
        folder = root / group
        for status in sorted(
            folder.glob("*/exit" if group == "operations" else "*.exit")
        ):
            op = group == "operations"
            name = status.parent.name if op else status.stem

            def path(key):
                return status.parent / key if op else folder / f"{name}.{key}"

            command = path("command.sh" if op else "command")
            launch = optional(command)
            log = path("log" if op else "stdout")
            yield dict(
                group=group,
                run=name,
                started_utc=time(path("start" if op else "started")),
                ended_utc=time(path("end" if op else "ended")),
                pid=optional(path("pid")),
                head=optional(path("commit")),
                exit=int(optional(status)),
                command_sha256=sha(command.read_bytes()) if launch else None,
                log_sha256=sha(log.read_bytes()) if log.exists() else None,
                cwd=(
                    launch.splitlines()[0].removeprefix("cd ")
                    if op and launch
                    else optional(path("cwd"))
                ),
                command=launch.split("\n", 1)[1] if op and launch else launch,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runtime", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    records = list(index(a.runtime))
    with a.out.open("xb") as f:
        f.write(csv_bytes(records))
    print(
        len(records),
        "finished receipts",
        sum(r["exit"] == 0 for r in records),
        "zero exits",
    )
