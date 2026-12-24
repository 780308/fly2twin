"""Record geometry checks separately from image generation and delivery."""
from pathlib import Path
from scripts.phase12.runtime import REPO, read, sha

PROTOCOL = REPO/"study/phase14/protocol.md"
FIRST = "fc38e431618cecccac3eb1e7c6f0c00439100447"
HASH = "59380d7fac3405566cdbfcf8d966d74e74562d8e7f999a6ba7565773a72b6fbf"


def sense(lab, request, name, check=False):
    raw = lab.history/"icl/reference_001/raw"
    material = lab.history/"physical/run_001/official_pov_001/living_room_code.tgz"
    world = lab.history/"icl/run_001/survey/world.json"
    cmd = ["scripts.phase14.sensor", "--scene", raw, "--materials", material, "--world", world,
           "--input", request, "--out", lab.run/name/"data", "--threads", "4"]
    if check:
        cmd.append("--check-only")
    folder = lab.stage(name, cmd, [request, raw, material, world])/"data"
    doc = read(folder/"manifest.json")
    if (doc["input_sha256"] != sha(request) or len(doc["frames"]) != len(read(request)["frames"])
            or (not check and doc["status"] != "PASS")):
        raise ValueError("Acquisition manifest mismatch")
    return folder


def propose(lab):
    if sha(PROTOCOL) != HASH:
        raise ValueError("Not the committed protocol")
    base = lab.history/"icl/run_001/A/scene"
    inputs = [base/"costmap.npz", base/"model.json", PROTOCOL]
    proposal = lab.stage("proposal", ["scripts.phase14.candidates", *inputs, lab.run/"proposal"], inputs)
    checks = sense(lab, proposal/"candidates.json", "check", check=True)
    return proposal, checks/"manifest.json"


def freeze(lab):
    p, c = propose(lab)
    base = lab.history/"icl/run_001/A/scene"
    inputs = [p, c, base/"costmap.npz", base/"model.json"]
    return lab.stage("lists", ["scripts.phase14.roster", *inputs, lab.run/"lists"], inputs)
