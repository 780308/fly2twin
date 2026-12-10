"""Retrieve the four official CAD meshes referenced by the frozen Burger URDF."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "90a68bd2e3c61c12966779da89d8eeaec82730e9"
BASE = f"https://raw.githubusercontent.com/ROBOTIS-GIT/turtlebot3/{REVISION}/turtlebot3_description/meshes/"
FILES = {
    "bases/burger_base.stl": "7d7f3329a437b43bbcbbec59f9a2d1df1d88b59c3882c543d979baf73670f025",
    "wheels/left_tire.stl": "578c9452ee51c2f71e5e6723b503d784e58a6ac317fa53ee308e645f204c8d6a",
    "wheels/right_tire.stl": "407aaf271ba7051c6186b220e1dc36b2a6eca688fced66a3347f49747b684596",
    "sensors/lds.stl": "98f0bd7046159f83caab9509293112ef13534368535669124b91b5114c3132f6",
}


def verify_assets(directory, download=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        p = directory / Path(name).name
        if p.exists():
            data = p.read_bytes()
        elif download:
            with urlopen(BASE + name, timeout=45) as response:
                data = response.read()
        else:
            raise FileNotFoundError(p)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected source digest: {name}")
        if not p.exists():
            with p.open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify_assets(parser.parse_args().directory, download=True)
