"""Serve the minimal E01 HTML package locally with video range requests."""

import argparse
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from scripts.reproduction.round2_serve import AssetHandler
from viewer.tools.serve import NoCache


class Handler(AssetHandler, NoCache):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()
    root = args.run.resolve() / "showcase"
    if not (root / "index.html").is_file():
        parser.error(f"No E01 showcase at {root}")
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(root))) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
