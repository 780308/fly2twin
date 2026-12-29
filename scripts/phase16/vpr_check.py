"""Compare the anonymous NetVLAD adapter with the unmodified hloc CLI on eight calibration images."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import torch


QUERY_IDS = np.array([0, 3, 7])
GALLERY_IDS = np.arange(8)
MODEL_FILE = "hub/netvlad/VGG16-NetVLAD-Pitts30K.mat"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def sandbox(python_root, hloc_root, checkpoint, mounts, extra_env=None):
    command = [
        "bwrap", "--unshare-all", "--new-session", "--die-with-parent", "--clearenv",
        "--proc", "/proc", "--tmpfs", "/tmp", "--dev", "/dev", "--tmpfs", "/dev/shm",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
    ]
    common_mounts = [
        ("/usr", "/usr"), ("/etc/ld.so.cache", "/etc/ld.so.cache"),
        (python_root, "/opt/python"), (hloc_root / "hloc", "/deps/hloc"),
        (checkpoint, f"/model/{MODEL_FILE}"),
    ]
    for src, dst in common_mounts:
        command.extend(("--ro-bind", str(src), dst))
    for mode, src, dst in mounts:
        command.extend((mode, str(src), dst))
    env = {
        "PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "HOME": "/tmp",
        "PYTHONNOUSERSITE": "1", "PYTHONPATH": "/deps", "TORCH_HOME": "/model",
        "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "4", "OMP_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "1",
    }
    if extra_env is not None:
        env.update(extra_env)
    for key, value in env.items():
        command.extend(("--setenv", key, value))
    return command


def run_case(root, python_root, hloc_root, checkpoint, deps, originals, rgbs, gallery_ids, names):
    from hloc.pairs_from_retrieval import get_descriptors

    root.mkdir()
    images = root / "images"
    images.mkdir()
    for original, name in zip(originals, names, strict=True):
        shutil.copyfile(original, images / name)
    query_names = [names[i] for i in QUERY_IDS]
    gallery_names = [names[i] for i in gallery_ids]
    (images / "q.txt").write_text("\n".join(query_names) + "\n", encoding="utf-8")
    (images / "g.txt").write_text("\n".join(gallery_names) + "\n", encoding="utf-8")
    by_name = {name: index for index, name in enumerate(names)}

    official_artifacts = root / "official"
    official_artifacts.mkdir()
    prefix = sandbox(python_root, hloc_root, checkpoint, [
        ("--ro-bind", images, "/images"), ("--bind", official_artifacts, "/official"),
        ("--ro-bind", deps / "h5py-3.13.0", "/h5py"),
        ("--ro-bind", deps / "pycolmap-4.2.1", "/pycolmap"),
    ], {"PYTHONPATH": "/deps:/h5py:/pycolmap", "PYTHONHASHSEED": "0"})
    official_extract = prefix + [
        "--", "/opt/python/bin/python", "-B", "-m", "hloc.extract_features", "--conf", "netvlad",
        "--image_dir", "/images", "--export_dir", "/official",
    ]
    official_pairs = prefix + [
        "--", "/opt/python/bin/python", "-B", "-m", "hloc.pairs_from_retrieval",
        "--descriptors", "/official/global-feats-netvlad.h5", "--output", "/official/pairs.txt",
        "--num_matched", "5", "--query_list", "/images/q.txt", "--db_list", "/images/g.txt",
    ]
    features = official_artifacts / "global-feats-netvlad.h5"

    read_log = root / "opens.log"
    resource_log = root / "time.log"
    read_log.touch()
    resource_log.touch()
    worker = sandbox(python_root, hloc_root, checkpoint, [
        ("--ro-bind", Path(__file__).with_name("vpr.py").resolve(), "/code/entry.py"),
        ("--bind", read_log, "/tmp/opens"), ("--bind", resource_log, "/tmp/time"),
    ]) + [
        "--chdir", "/code", "--", "strace", "-f", "-qq", "-yy", "-s", "512",
        "-e", "trace=open,openat,connect,socket", "-o", "/tmp/opens", "/usr/bin/time",
        "-v", "-o", "/tmp/time", "/opt/python/bin/python", "-B", "/code/entry.py",
    ]
    cmds = {"official_extract": official_extract, "official_pairs": official_pairs, "worker": worker}
    (root / "commands.json").write_text(json.dumps(cmds, indent=2) + "\n", encoding="utf-8")
    for command in (official_extract, official_pairs):
        subprocess.run(command, check=True)

    inp = root / "stream.in"
    with inp.open("xb") as stream:
        for array in (rgbs[QUERY_IDS], rgbs[gallery_ids]):
            np.save(stream, array, allow_pickle=False)
    with inp.open("rb") as stdin, (root / "result").open("xb") as stdout, (root / "stderr").open("x") as stderr:
        subprocess.run(worker, stdin=stdin, stdout=stdout, stderr=stderr, check=True)
    with (root / "result").open("rb") as stream:
        scores, q_desc, g_desc, timing, q_seconds = (np.load(stream, allow_pickle=False) for _ in range(5))
        assert stream.read(1) == b""
    assert scores.shape == (3, 8) and q_desc.shape == (3, 4096) and g_desc.shape == (8, 4096)
    assert scores.dtype == q_desc.dtype == g_desc.dtype == np.float32
    assert timing.dtype == q_seconds.dtype == np.float64
    assert timing.shape == (5,) and q_seconds.shape == (3,)
    assert (timing[:4] > 0).all() and timing[-1] == 0 and (q_seconds > 0).all()
    opened_files = read_log.read_text()
    assert f"/model/{MODEL_FILE}" in opened_files
    assert "/images/" not in opened_files and "AF_INET" not in opened_files
    max_rss_kib = next(int(line.rsplit(":", maxsplit=1)[1]) for line in resource_log.read_text().splitlines()
                       if "Maximum resident set size" in line)

    q_official = get_descriptors(query_names, features)
    g_official = get_descriptors(gallery_names, features)
    official_scores = torch.einsum("id,jd->ij", q_official, g_official).numpy()
    desc_error = float(max(np.max(np.abs(q_desc - q_official.numpy())), np.max(np.abs(g_desc - g_official.numpy()))))
    score_error = float(np.max(np.abs(scores - official_scores)))
    norm_error = float(np.max(np.abs(np.linalg.norm(g_desc, axis=1) - 1)))
    assert desc_error <= 1e-6 and score_error <= 1e-6 and norm_error <= 1e-6

    official_top5 = {int(query): [] for query in QUERY_IDS}
    for row in (official_artifacts / "pairs.txt").read_text().splitlines():
        query_name, gallery_name = row.split()
        official_top5[by_name[query_name]].append(by_name[gallery_name])
    project_top5 = {}
    self_cosines = []
    for i, query in enumerate(QUERY_IDS):
        index = np.lexsort((gallery_ids, -scores[i]))
        # Eligibility of CLI pairs for parity only. The experiment ranks the complete row.
        eligible = index[(gallery_ids[index] != query) & (scores[i, index] >= 0)]
        assert official_top5[int(query)] == gallery_ids[eligible[:5]].tolist()
        project_top5[int(query)] = gallery_ids[index[:5]].tolist()
        self_cosine = float(scores[i, gallery_ids == query].item())
        assert abs(self_cosine - 1) <= 1e-6
        self_cosines.append(self_cosine)

    receipt = {
        "gallery_ids_in_array_order": gallery_ids.tolist(), "filename_by_id": names,
        "official_top5_id_by_query": official_top5, "adapter_top5_id_by_query_without_cli_masks": project_top5,
        "self_cosines": self_cosines, "descriptor_abs_max": desc_error,
        "score_abs_max": score_error, "l2_norm_abs_error_max": norm_error,
        "timings": timing.tolist(), "query_seconds": q_seconds.tolist(),
        "worker_max_rss_kib": max_rss_kib, "network_socket_observed": False,
        "input_sha256": digest(inp), "output_sha256": digest(root / "result"),
    }
    inverse_order = np.argsort(gallery_ids)
    return receipt, (scores[:, inverse_order], q_desc, g_desc[inverse_order])


def main():
    import h5py
    from hloc.pairs_from_retrieval import pairs_from_score_matrix
    import pycolmap
    import scipy
    import torchvision

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-rgb", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--python-root", required=True, type=Path)
    parser.add_argument("--hloc-root", required=True, type=Path)
    parser.add_argument("--tools", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.output.mkdir()
    originals = [args.calibration_rgb / f"b{index:03}_h140.png" for index in GALLERY_IDS]
    rgbs = []
    for path in originals:
        with Image.open(path) as image:
            assert image.mode == "RGB" and image.size == (640, 480)
            rgbs.append(np.asarray(image))
    rgbs = np.stack(rgbs)

    rng = np.random.default_rng(16006)
    permuted = rng.permutation(GALLERY_IDS)
    assert not np.array_equal(permuted, GALLERY_IDS)
    cases = (
        ("original", GALLERY_IDS, [f"cal_{idx:02}.png" for idx in GALLERY_IDS]),
        ("permuted", permuted, [f"anon_{idx:02}.png" for idx in rng.permutation(GALLERY_IDS)]),
    )
    results = [run_case(args.output / mode, args.python_root, args.hloc_root, args.checkpoint, args.tools,
                        originals, rgbs, gallery, names) for mode, gallery, names in cases]
    (original, a), (scrambled, b) = results
    permute_abs_max = [float(np.max(np.abs(x - y))) for x, y in zip(a, b, strict=True)]
    assert max(permute_abs_max) <= 1e-6
    assert original["official_top5_id_by_query"] == scrambled["official_top5_id_by_query"]
    assert original["adapter_top5_id_by_query_without_cli_masks"] == scrambled["adapter_top5_id_by_query_without_cli_masks"]

    toy = np.array([[0.9, 0.7, 0.7, 0.0, -0.1, -0.2]], dtype=np.float32)
    invalid = np.array([[True, False, False, False, False, False]])
    toy_pairs = pairs_from_score_matrix(toy.copy(), invalid, 5, min_score=0)
    toy_stable = np.lexsort((np.arange(6), -toy[0]))[:5].tolist()
    assert set(toy_pairs) == {(0, 1), (0, 2), (0, 3)} and toy_stable == [0, 1, 2, 3, 4]
    source_commit = subprocess.check_output(["git", "-C", args.hloc_root, "rev-parse", "HEAD"], text=True).strip()
    assert source_commit == "d61b6428484848b501c59c39b903a0fd9552b4bf"
    source_files = ["LICENSE", "hloc/extract_features.py", "hloc/extractors/netvlad.py", "hloc/pairs_from_retrieval.py"]
    proof = {
        "status": "PASS", "seed": 16006, "query_ids": QUERY_IDS.tolist(),
        "calibration_pngs": {p.name: digest(p) for p in originals}, "rgb_array_sha256": sha256(rgbs.tobytes()).hexdigest(),
        "checkpoint_sha256": digest(args.checkpoint), "worker_sha256": digest(Path(__file__).with_name("vpr.py")),
        "hloc_source_commit": source_commit, "hloc_sources_sha256": {p: digest(args.hloc_root / p) for p in source_files},
        "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "h5py": h5py.__version__, "pycolmap": pycolmap.__version__,
        "after_inverse_permutation_max_abs_diff": permute_abs_max, "cases": [original, scrambled],
        "toy_official_pairs": toy_pairs, "toy_stable_unmasked_top5": toy_stable,
    }
    proof_json = json.dumps(proof, indent=2, sort_keys=True) + "\n"
    (args.output / "proof.json").write_text(proof_json, encoding="utf-8")
    print(proof_json)


if __name__ == "__main__":
    main()
