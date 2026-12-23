"""Run a command with a durable local receipt and a merged stdout/stderr log."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required")
    receipt = args.receipt.resolve()
    receipt.parent.mkdir(parents=True, exist_ok=True)
    logfile = receipt.with_suffix(".log")
    with logfile.open("xb") as log:
        started = time.perf_counter()
        data = {
            "start_utc": datetime.now(timezone.utc).isoformat(), "cwd": os.getcwd(),
            "command": command, "log": str(logfile), "recorder_pid": os.getpid(),
            "state": "STARTING", "exit_code": None,
        }
        write_json(receipt, data)
        try:
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
                data.update(pid=process.pid, state="RUNNING")
                write_json(receipt, data)
                code = process.wait()
        except OSError as exc:
            log.write(f"{type(exc).__name__}: {exc}\n".encode())
            code = 127
        finally:
            data.update(state="EXITED", exit_code=locals().get("code"),
                        seconds=time.perf_counter() - started,
                        end_utc=datetime.now(timezone.utc).isoformat())
            write_json(receipt, data)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
