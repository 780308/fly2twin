"""Serve a completed offline delivery on loopback and exercise it in Chromium."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading


def check(delivery, output, tools):
    handler = partial(SimpleHTTPRequestHandler, directory=delivery)
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/'
            subprocess.run(['node', Path(__file__).with_name('check_viewer.cjs'), url,
                            output, tools], check=True)
        finally:
            server.shutdown()
            thread.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['delivery', 'output', 'tools']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(args.delivery, args.output, args.tools)
