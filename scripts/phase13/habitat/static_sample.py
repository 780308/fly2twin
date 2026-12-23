"""Verify two official scene64 PointNav pairs and one displaced goal."""

import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav", type=Path, required=True)
    parser.add_argument("--navmesh", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()

    with gzip.open(options.episodes, "rt") as stream:
        episodes = json.load(stream)["episodes"]
    selected = sorted(episodes, key=lambda row: int(row["episode_id"]))[:2]
    if len(selected) != 2 or any(not p["scene_id"].endswith("/scene64.gs.ply") for p in selected):
        raise ValueError("Expected official scene64 examples")
    pairs = [
        {"id": f"episode_{row['episode_id']}", "start": row["start_position"],
         "goal": row["goals"][0]["position"]}
        for row in selected
    ]
    lifted = [*pairs[0]["goal"]]
    lifted[1] += 10
    pairs.append(pairs[0] | {"id": "episode_0_goal_lifted_10m", "goal": lifted})

    options.out.mkdir()
    inputs = options.out / "queries.json"
    output = options.out / "paths.json"
    with inputs.open("x") as stream:
        json.dump({"frame": "Y_UP_m", "vertical_tolerance_m": 0.5, "paths": pairs}, stream, indent=2)
        stream.write("\n")
    subprocess.run([options.nav, "query", options.navmesh, inputs, output], check=True)
    report = json.loads(output.read_text())
    verified = []
    for expected, row in zip(selected, report["paths"][:2], strict=True):
        length = expected["info"]["geodesic_distance"]
        if (not row["start_navigable"] or not row["goal_navigable"] or not row["official_find_path"] or
                len(row["official_waypoints"]) < 2 or
                not math.isclose(row["official_geodesic_distance_m"], length, abs_tol=1e-4)):
            raise ValueError(f"Episode {row['id']} differs from the published query")
        verified.append({"id": row["id"], "published_length_m": length,
                         "actual_length_m": row["official_geodesic_distance_m"]})
    control = report["paths"][2]
    if not control["start_navigable"] or control["goal_navigable"] or control["official_find_path"]:
        raise ValueError("The lifted endpoint should be outside the NavMesh")
    if math.isclose(verified[0]["actual_length_m"], verified[1]["actual_length_m"], abs_tol=0.01):
        raise ValueError("Expected the two published pairs to produce different path lengths")
    with (options.out / "verification.json").open("x") as stream:
        json.dump({"status": "PASS", "verified": verified, "lifted_goal": control}, stream, indent=2)
        stream.write("\n")
    print(f"Verified two published scene64 episode distances and the unreachable lifted goal at {output}")


if __name__ == "__main__":
    main()
