"""Encode the entire SH3 PLY into the viewer's optional quantized SPZ format."""

import argparse
import gzip
import json
from pathlib import Path
import struct

from recon.io.common import dump
from recon.io.ply import read_ply
from viewer.tools.prepare_web import encode
from scripts.phase9.visual.input_data import digest


def run(output, exports, arms=("T1", "T2")):
    if len(arms) != len(exports) or len(set(arms)) != len(arms):
        raise ValueError("Provide one distinct experiment name per export")
    output.mkdir(parents=True)
    receipt = {}
    for arm, export in zip(arms, exports):
        scene = json.loads((export / "scene.json").read_text())
        model = export / scene["preferred_model"]["path"]
        if scene["preferred_model"]["sh_degree"] != 3:
            raise ValueError("Expected full SH3 input for SPZ")
        points = read_ply(model)
        if len(points) != scene["gaussian_count"]:
            raise ValueError("PLY count mismatches scene")
        out = output / f"{arm}_full_sh3.spz"
        report = encode(points, 3, out)
        with gzip.open(out, "rb") as stream:
            magic, version, count, degree, _fractional_bits, _flags, _reserved = struct.unpack("<IIIBBBB", stream.read(16))
            if (magic, version, count, degree) != (0x5053474e, 3, len(points), 3):
                raise ValueError("Invalid SPZ header after reopening")
            payload_bytes = sum(len(block) for block in iter(lambda: stream.read(2**20), b""))
        if payload_bytes != count * (9+1+3+3+4+45):
            raise ValueError("Truncated or extended SPZ payload")
        receipt[arm] = dict(report, filename=out.name, source_ply_sha256=digest(model), format="SPZ v3 full count; lossy quantization")
    dump(output / "spz_receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("exports", type=Path, nargs="+")
    parser.add_argument("--arms", nargs="+", choices=("T1", "T2", "T3"), default=("T1", "T2"))
    args = parser.parse_args()
    run(args.output, args.exports, args.arms)
