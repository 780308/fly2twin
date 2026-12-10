"""Source readers shared by the independent evidence programs."""
import hashlib

import numpy as np


def require(condition, error):
    if not condition:
        raise ValueError(error)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_ply(path):
    with path.open("rb") as stream:
        require(stream.readline().strip() == b"ply", "Missing PLY identifier")
        require(stream.readline().strip() == b"format binary_little_endian 1.0", "Unexpected PLY format")
        header = []
        for line in stream:
            if line.strip() == b"end_header":
                break
            header.append(line.decode("ascii").strip().split())
        elements = {row[1]: int(row[2]) for row in header if row[0] == "element"}
        properties = [row[1:] for row in header if row[0] == "property"]
        expected = ([["double", key] for key in ("x", "y", "z", "nx", "ny", "nz")]
                    + [["uchar", key] for key in ("red", "green", "blue")]
                    + [["list", "uchar", "uint", "vertex_indices"]])
        require(properties == expected, "Unexpected archived TSDF PLY schema")
        vertices = np.fromfile(stream, dtype=[("vectors", "<f8", (2, 3)), ("rgb", "u1", 3)],
                               count=elements["vertex"])
        faces = np.fromfile(stream, dtype=[("n", "u1"), ("indices", "<u4", 3)], count=elements["face"])
        require(len(vertices) == elements["vertex"] and len(faces) == elements["face"] and not stream.read(1),
                "Unexpected byte count in RGB-D mesh")
        require(np.all(faces["n"] == 3) and faces["indices"].max() < len(vertices), "Bad PLY face")
    return vertices["vectors"][:, 0], vertices["vectors"][:, 1], vertices["rgb"], faces["indices"]
