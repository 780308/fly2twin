"""Authorize confirmation in the host process and bind its stage parents."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

from .common import ARMS, COUNT, digest, load
from .isolation import BASE_SOFTWARE, CONFIG, PHYSICAL, REFERENCE_SOFTWARE, REPO


STUDY = Path("study/phase14")
LOCK = STUDY / "confirmation.json"
PROTOCOL = STUDY / "protocol.md"
FROZEN = STUDY / "evidence/physical/frozen_paths.json"
CANDIDATES = Path("freeze/result/confirm.json")
ASSET_FILES = ("map/observed_free_map.npz", "measured_collision.usdc")
BUILD_FIELDS = ("arm", "status", "input_frames", "manifest_sha256", "fusion_inputs", "map_config_sha256",
                "robot_model_sha256", "assets", "triangle_counts", "pairing", "world")


def committed(repo, path, revision="HEAD"):
    command = ["git", "show", f"{revision}:{path}"]
    git = subprocess.run(command, cwd=repo, capture_output=True, check=False)
    local = repo / path
    if git.returncode or local.is_symlink() or not local.is_file() or local.read_bytes() != git.stdout:
        raise ValueError(f"Confirm requires locked and working-tree bytes to agree: {path}")
    return git.stdout


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def exact_path(actual, expected):
    if actual.resolve() != expected or expected.resolve() != expected:
        raise ValueError(f"Wrong confirmation path: {actual}; expected {expected}")


def read_lock(repo):
    lock = committed(repo, LOCK)
    seal = json.loads(lock)
    protocol = sha256(committed(repo, PROTOCOL)).hexdigest()
    frozen_bytes = committed(repo, FROZEN)
    frozen = json.loads(frozen_bytes)
    if (seal["labels_released_before_lock"] is not False or seal["protocol"] != protocol
            or seal["physical_candidate_summary"] != sha256(frozen_bytes).hexdigest()
            or frozen["protocol_sha256"] != protocol or frozen["confirm"]["file"] != str(CANDIDATES)
            or seal["physical_paths"] != frozen["confirm"]["sha256"]
            or seal["physical_root"] != frozen["runtime_root"] or set(seal["physical_builds"]) != set(ARMS)):
        raise ValueError("Protocol or physical inputs disagree with the committed confirmation lock")
    module_files = {str(path.relative_to(repo)) for path in (repo / PHYSICAL).glob("*.py")}
    locked_modules = {name for name in seal["code"] if Path(name).parent == PHYSICAL and name.endswith(".py")}
    if module_files != locked_modules:
        raise ValueError("Physical confirmation module inventory changed after the lock")
    code = {*BASE_SOFTWARE, *REFERENCE_SOFTWARE, str(CONFIG.relative_to(REPO)),
            "scripts/phase14/acquire.py", "scripts/phase14/seal.py", *module_files}
    for name in sorted(code):
        if sha256(committed(repo, Path(name))).hexdigest() != seal["code"].get(name):
            raise ValueError(f"Physical confirmation implementation changed after the lock: {name}")
    reference_path = STUDY / "evidence/physical/reference_dev.json"
    reference_bytes = committed(repo, reference_path)
    if reference_bytes != committed(repo, reference_path, seal["source"]):
        raise ValueError("Independent geometry calibration changed after development")
    return (seal, sha256(lock).hexdigest(), json.loads(reference_bytes)["published_registration"],
            {name: seal["code"][name] for name in sorted(code)})


def check_builds(root, sealed_root, seal, replay):
    builds = {}
    for arm in ARMS:
        entry = root / f"build_{arm}/result"
        receipt = entry / "build.json"
        sealed = sealed_root / f"{arm}.json" if replay else receipt
        exact_path(receipt, receipt)
        exact_path(sealed, sealed)
        original = digest(sealed)
        if original != seal["physical_builds"][arm]:
            raise ValueError(f"Original {arm} build receipt differs from confirmation lock")
        locked, actual = load(sealed), load(receipt)
        if any(locked[key] != actual[key] for key in BUILD_FIELDS):
            raise ValueError(f"Independent {arm} build changed locked observations, geometry or parameters")
        if (actual["arm"], actual["status"], actual["input_frames"]) != (arm, "PASS", COUNT):
            raise ValueError(f"Incomplete physical build: {arm}")
        if set(actual["assets"]) != set(ASSET_FILES):
            raise ValueError(f"Unexpected physical assets: {arm}")
        for name, digest_value in actual["assets"].items():
            exact_path(entry / name, entry / name)
            if digest(entry / name) != digest_value:
                raise ValueError(f"Physical asset changed after build: {arm}/{name}")
        builds[arm] = {"actual_receipt_sha256": digest(receipt), "sealed_receipt_sha256": original,
                       "manifest_sha256": actual["manifest_sha256"], "assets": actual["assets"],
                       "actual_fusion_protocol_sha256": actual["fusion_protocol_sha256"],
                       "sealed_fusion_protocol_sha256": locked["fusion_protocol_sha256"]}
    return builds


def parent_result(root, stage, name, signature):
    nominal = root / stage
    audit_file = nominal / "audit.json"
    exact_path(audit_file, audit_file)
    audit = load(audit_file)
    path = nominal / "result" / name
    exact_path(path, path)
    prior = audit.get("confirmation", {})
    signed = {key: value for key, value in prior.items() if key not in ("signature", "stage", "inputs")}
    if (audit.get("returncode") != 0 or not audit.get("bubblewrap") or prior.get("signature") != signature
            or fingerprint(signed) != signature or prior.get("stage") != stage
            or audit.get("writable_host_paths") != [str(nominal / "result")]
            or audit.get("confirmation_outputs", {}).get(name) != digest(path)):
        raise ValueError(f"Parent did not finish under the same confirmation lock or its output changed: {path}")
    actual_mounts = {target: Path(source).resolve() for source, target in audit["data_read_only"].items()}
    if any(actual_mounts.get(target) != Path(record["path"]) for target, record in prior["inputs"].items()):
        raise ValueError(f"Parent mounted a different confirmation source: {path}")
    return path


def authorize(args, repo=REPO):
    seal, lock_digest, reference, code = read_lock(repo)
    official = Path(seal["physical_root"])
    if not official.is_absolute() or official.resolve() != official:
        raise ValueError("Confirmation lock must identify a canonical official root")
    replay = args.replay_root is not None
    root = args.replay_root.resolve(strict=True) if replay else official
    if replay and (root.is_relative_to(official) or official.is_relative_to(root)):
        raise ValueError("A cold replay requires a directory separate from the official physical root")
    candidates = root / CANDIDATES
    exact_path(candidates, candidates)
    if digest(candidates) != seal["physical_paths"]:
        raise ValueError("Candidates differ from the confirmation lock")
    builds = check_builds(root, root / "sealed_builds", seal, replay)
    identity = {"confirmation_lock_sha256": lock_digest, "protocol_sha256": seal["protocol"],
                "official_root": str(official), "execution_root": str(root), "mode": "cold_replay" if replay else "official",
                "candidate_sha256": seal["physical_paths"], "builds": builds, "code": code}
    signature = fingerprint(identity)

    stage = {"reference": "reference_confirm", "score": "score_confirm"}.get(args.action)
    files = {}
    if args.action == "reference":
        exact_path(args.candidates, candidates)
        files["/reference/candidates"] = candidates
        for name, expected in (("obj", "obj_sha256"), ("world", "world_sha256"), ("basis", "basis_sha256")):
            path = getattr(args, name).resolve(strict=True)
            if digest(path) != reference[expected]:
                raise ValueError(f"Reference {name} differs from the registered independent geometry")
            files[f"/reference/{name}"] = path
    elif args.action == "predict":
        choices = {root / f"build_{arm}/result": arm for arm in ARMS}
        source = args.asset.resolve()
        if source not in choices:
            raise ValueError("Confirmation prediction requires a build under the selected physical root")
        arm = choices[source]
        stage = f"confirm_{arm}"
        path = parent_result(root, "reference_confirm", "paths.json", signature)
        exact_path(args.paths, path)
        files = {"/paths.json": path, **{f"/asset/{name}": source / name for name in ("build.json", *ASSET_FILES)}}
    elif args.action == "score":
        for name, parent, filename in (("paths", "reference_confirm", "paths.json"),
                                        ("reference", "reference_confirm", "reference.json"),
                                        ("h", "confirm_H", "predictions.json"),
                                        ("m90", "confirm_M90", "predictions.json")):
            path = parent_result(root, parent, filename, signature)
            exact_path(getattr(args, name), path)
            files[f"/join/{name}"] = path
    exact_path(args.out, root / stage)
    mounts = {target: {"path": str(path), "sha256": digest(path)} for target, path in files.items()}
    return identity | {"signature": signature, "stage": stage, "inputs": mounts}


def verify_mounts(receipt, mounts, code_hashes):
    if any(receipt["code"].get(name) != value for name, value in code_hashes.items()):
        raise ValueError("Actual worker source differs from the physical confirmation lock")
    actual = {target: Path(source).resolve(strict=True) for source, target in mounts.items()}
    for target, registered in receipt["inputs"].items():
        path = actual.get(target)
        if path != Path(registered["path"]) or digest(path) != registered["sha256"]:
            raise ValueError(f"Worker will mount a different confirmation parent: {target}")


def confirm_outputs(receipt, result):
    stage = receipt["stage"]
    inputs = {target: entry["sha256"] for target, entry in receipt["inputs"].items()}
    if stage == "reference_confirm":
        files = ("paths.json", "reference.json", "candidate_audit.json")
        paths, reference, candidates = (load(result / name) for name in files)
        if (any(row["split"] != "confirm" or row["candidates_sha256"] != receipt["candidate_sha256"]
                for row in (paths, reference, candidates)) or reference["paths_sha256"] != digest(result / "paths.json")
                or any(reference["reference_source"][field] != inputs[f"/reference/{name}"] for name, field in
                       (("obj", "obj_sha256"), ("world", "world_transform_sha256"), ("basis", "obj_basis_sha256")))):
            raise ValueError("Reference did not use the locked candidates and geometry")
    elif stage == "score_confirm":
        files = ("paths.csv", "summary.json")
        score = load(result / "summary.json")
        if (score["split"] != "confirm" or score["paths_sha256"] != inputs["/join/paths"]
                or score["reference_sha256"] != inputs["/join/reference"]
                or score["predictions_sha256"] != {arm: inputs[f"/join/{arm.lower()}"] for arm in ARMS}
                or score["build_sha256"] != {arm: receipt["builds"][arm]["actual_receipt_sha256"] for arm in ARMS}
                or score["table_sha256"] != digest(result / "paths.csv")):
            raise ValueError("Score did not use the locked reference and predictions")
    else:
        files = ("predictions.json",)
        prediction = load(result / files[0])
        arm = stage.removeprefix("confirm_")
        build = receipt["builds"][arm]
        if (prediction["split"] != "confirm" or prediction["arm"] != arm
                or prediction["paths_sha256"] != inputs["/paths.json"] or prediction["build_sha256"] != build["actual_receipt_sha256"]
                or prediction["group_manifest_sha256"] != build["manifest_sha256"] or prediction["asset_sha256"] != build["assets"]):
            raise ValueError("Prediction did not use the locked paths and build")
    return {name: digest(result / name) for name in files}
