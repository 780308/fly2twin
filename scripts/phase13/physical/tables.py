"""Export shareable per-path tables from completed physical evaluations."""

import argparse
import csv
from pathlib import Path

from .evaluate import load


def rows_for_table(evidence, reference_evidence=None):
    record = load(evidence)
    reference_rows = {}
    if reference_evidence:
        independent = load(reference_evidence)
        if any(independent[key] != record[key] for key in ("queries_sha256", "split", "frame")):
            raise ValueError("Independent proposed-path labels do not match the evaluated split")
        reference_rows = {row["id"]: row for row in independent["paths"]}
        if set(reference_rows) != {row["id"] for row in record["paths"]}:
            raise ValueError("Independent proposed-path labels do not cover the evaluated split")
    for row in record["paths"]:
        physical = row["fixed_segment"]
        grid_path = row["connectivity"]["grid"]["body"]
        external = row["connectivity"]["external"]
        proposal = external.get("proposed", {}).get("original_endpoint_bridges_common_sweep", {})
        source = reference_rows.get(row["id"], {}).get("proposed_path_reference", {})
        reference_proposal = source.get("original_endpoint_bridges_common_sweep", {})
        columns = {key: row[key] for key in ("id", "group", "split")}
        columns |= {f"{name}_{axis}_m": val for name in ("start", "goal") for axis, val in zip("xyz", row[name])}
        for source_name, data in (("grid", physical["grid"]), ("usd", physical["loaded_collision"]),
                                  ("gt", row["reference"])):
            for variant, values in data.items():
                prefix = f"{source_name}_{variant}"
                columns[f"{prefix}_status"] = values["status"]
                if source_name == "grid":
                    columns[f"{prefix}_occupied_centerline_distance_m"] = values["nearest_occupied_centerline_m"]
                else:
                    columns[f"{prefix}_nearest_obstacle_distance_lower_m"] = values.get("nearest_triangle_centerline_lower_m")
                    columns[f"{prefix}_nearest_obstacle_distance_upper_m"] = values.get("nearest_triangle_centerline_upper_m")
                    columns[f"{prefix}_support_boundary_distance_m"] = values.get("support_centerline_to_boundary_m")
        yield columns | {
            "grid_connectivity": grid_path["status"], "grid_path_length_m": grid_path["length_m"],
            "grid_path_usd_body": grid_path.get("common_sweep", {}).get("status"),
            "D_original_endpoints_connectivity": external["status"],
            "D_direct_segment_reachable": external.get("direct_segment_reachable"),
            "D_path_length_reported_m": external.get("length_m"),
            "D_path_length_anchored_xy_m": external.get("proposed", {}).get("anchored_length_xy_m"),
            "D_body_anchor_sweep_usd": proposal.get("body", {}).get("status"),
            "D_margin_anchor_sweep_usd": proposal.get("with_margin", {}).get("status"),
            "D_body_anchor_sweep_gt": reference_proposal.get("body", {}).get("status"),
            "D_margin_anchor_sweep_gt": reference_proposal.get("with_margin", {}).get("status"),
            "D_body_anchor_gt_distance_lower_m": reference_proposal.get("body", {}).get("nearest_triangle_centerline_lower_m"),
            "D_body_anchor_gt_distance_upper_m": reference_proposal.get("body", {}).get("nearest_triangle_centerline_upper_m"),
        }


def export(evidence, out, reference_paths=None):
    rows = list(rows_for_table(evidence, reference_paths))
    if not rows:
        raise ValueError("The requested evaluation contains no paths")
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} measured paths to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-paths", type=Path)
    export(**vars(parser.parse_args()))
