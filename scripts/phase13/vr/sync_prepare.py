"""Prepare an isolated copy of the dry-run entry with two synchronous RGB observations."""

import argparse
import difflib
from pathlib import Path

from .record import write_json
from .render import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = args.source.read_text()
    old = "        return await super().advance(command, phase, leg, brake)\n"
    new = """        if self.tick in (412, 440):
            from sync_hook import before_step
            before_step(self)
        result = await super().advance(command, phase, leg, brake)
        if self.tick in (412, 413, 440, 441):
            if '/vr_hook' not in sys.path:
                sys.path.insert(0, '/vr_hook')
            from sync_hook import observe
            observe(self)
        return result
"""
    if text.count(old) != 1:
        raise ValueError("The expected LongPatrol.advance entry has changed")
    updated = text.replace(old, new)
    compile(updated, str(args.output / "run.py"), "exec")
    (args.output / "run.py").write_text(updated)
    (args.output / "run.diff").write_text("".join(difflib.unified_diff(text.splitlines(True), updated.splitlines(True),
                                                                      fromfile="run.py", tofile="run.py (VR probe)")))
    write_json(args.output / "entry_identity.json", {"baseline": fingerprint(args.source),
                                                    "hooked": fingerprint(args.output / "run.py"),
                                                    "hook": fingerprint(Path(__file__).with_name("sync_hook.py"))})


if __name__ == "__main__":
    main()
