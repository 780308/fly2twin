"""Coordinator only. Never pass these paths to the visual worker."""

from pathlib import Path
from scripts.phase12.runtime import REPO, read

WORK = REPO.parent / "fly2twin_work"
R = WORK / "phase17_pose_verification"
O = WORK / "phase16_localization_retrieval"
F = WORK / "phase15_task_real2sim"
H = WORK / "phase14_robot_view/icl/main_001"
D = REPO / "study/phase17"
E = D / "evidence"
OLD = ("dev", "confirm", "icl")
NEW = ("room17", "route17")
PRIMARY = "AlexNet_V11_X"


def inputs(batch):
    if batch in NEW:
        return {
            k: Path(v)
            for k, v in read(R / "scene/inputs.json")[batch].items()
            if k != "truth"
        }
    if batch == "icl":
        return dict(
            scene=H / "package/M90/scene",
            local=H / "observe/dev/A_M90/gallery",
            cameras=H / "lists/gallery_low.json",
            query=H / "capture/confirm/data",
        )
    if batch not in OLD:
        raise ValueError(batch)
    return dict(
        scene=F / "room/build_001/package/M90/scene",
        local=F / "room/build_001/observe/M90/gallery",
        cameras=F / "room/prep_001/lists/gallery_low.json",
        query=F / "room/prep_001/capture_001/confirm"
        if batch == "dev"
        else O / "room/holdout_confirm_001",
    )


def conditions(batch):
    for desc in ("AlexNet", "NetVLAD"):
        for variant in ("V11", "V00"):
            if batch in NEW and (desc, variant) == ("NetVLAD", "V00"):
                continue
            yield desc, variant


def old_root(batch, desc, variant):
    if batch == "icl":
        return (
            O
            / "icl"
            / ("reg" + ("Alex" if desc == "AlexNet" else "Net") + variant[1:] + "_001")
        )
    return O / "room" / (batch + "_001")
