"""Relink the original Habitat navigation objects with read-only diagnostic wrappers."""

import argparse
from pathlib import Path
import shlex
import subprocess


RECAST_SYMBOLS = {
    "RASTER": "rcRasterizeTriangles",
    "LOW": "rcFilterLowHangingWalkableObstacles",
    "LEDGE": "rcFilterLedgeSpans",
    "CLEARANCE": "rcFilterWalkableLowHeightSpans",
    "COMPACT": "rcBuildCompactHeightfield",
    "ERODE": "rcErodeWalkableArea",
    "REGIONS": "rcBuildRegions",
    "CONTOURS": "rcBuildContours",
    "DETAIL": "rcBuildPolyMeshDetail",
    "STRAIGHT": "dtNavMeshQuery::findStraightPath",
}


def execute(command, cwd):
    print(shlex.join(str(item) for item in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build, output = args.build.resolve(strict=True), args.output.resolve(strict=True)
    recipe = build / "CMakeFiles/phase13_habitat_nav.dir"
    link = shlex.split((recipe / "link.txt").read_text())
    compiler = link[0]
    flags = []
    for line in (recipe / "flags.make").read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            flags.extend(shlex.split(line.split("=", maxsplit=1)[1]))
    official = next(argument for argument in link if argument.endswith("PathFinder.cpp.o"))
    undefined = [row.split()[-1] for row in subprocess.check_output(["nm", "-u", official], cwd=build, text=True).splitlines()]
    names = subprocess.check_output(["c++filt", *undefined], text=True).splitlines()
    symbols = {
        macro: next(symbol for symbol, name in zip(undefined, names, strict=True) if name.startswith(recast + "("))
        for macro, recast in RECAST_SYMBOLS.items()
    }
    compiled = output / "trace.o"
    source = Path(__file__).with_name("trace.cpp").resolve()
    execute([compiler, *flags, *(f'-D{k}="{v}"' for k, v in symbols.items()),
             "-c", source, "-o", compiled], build)
    link[link.index("-o") + 1] = str(output / "nav_inspect")
    link.insert(link.index("-o"), compiled)
    execute([*link, *(f"-Wl,--wrap={s}" for s in symbols.values())], build)


if __name__ == "__main__":
    main()
