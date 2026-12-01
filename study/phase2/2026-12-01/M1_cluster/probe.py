"""Capture routing, TCP and noninteractive OpenSSH results for the registered hosts."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

config = Path(__file__).with_name("ssh_config").resolve()
targets = {"bastion": "100.66.1.8", "gpu4090": "10.25.64.22", "gpu5090": "10.25.64.20"}
ssh = ["ssh", "-F", str(config)]


def command(args):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=18)
    return {"argv": args, "rc": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}


def probe(item):
    alias, address = item
    start = time.monotonic()
    try:
        with socket.create_connection((address, 22), 5):
            tcp = "connected"
    except OSError as exc:
        tcp = str(exc)
    elapsed = time.monotonic() - start
    resolved = command(ssh + ["-G", alias])
    resolved["stdout"] = [line for line in resolved["stdout"].splitlines()
                          if line.split()[0] in {"hostname", "port", "user", "proxyjump", "batchmode"}]
    login = command(ssh + [alias, "hostname"])
    return dict(alias=alias, address=address, port=22, tcp=tcp, tcp_seconds=elapsed,
                route=command(["ip", "route", "get", address]), resolved=resolved, login=login)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(probe, targets.items()))
    permissions = {}
    for name in [".ssh", ".ssh/config", ".ssh/known_hosts"]:
        path = Path.home() / name
        permissions[name] = oct(path.stat().st_mode & 0o777) if path.exists() else None
    record = dict(timestamp=datetime.datetime.now().astimezone().isoformat(), hostname=socket.gethostname(),
                  code=command(["git", "rev-parse", "HEAD"]), agent_socket=bool(os.getenv("SSH_AUTH_SOCK")),
                  file_modes=permissions, targets=results)
    with Path(sys.argv[1]).open("x") as stream:
        json.dump(record, stream, indent=2)
