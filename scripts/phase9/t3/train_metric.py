"""Execute the original Phase IX fit with one isolated optical-z loss substitution."""

import argparse
from functools import partial
import json
from pathlib import Path
from types import FunctionType

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from recon.gaussian.losses import inverse_depth_pearson
from recon.gaussian.train import train
from recon.io.common import dump
from scripts.phase9.visual.fit import fit
from scripts.phase9.visual.input_data import digest


def metric_loss(predicted, measured, mask, settings):
    norm = settings["metric_normalization_m"]
    smooth = smooth_l1_loss(predicted[mask]/norm, measured[mask]/norm,
                            beta=settings["metric_depth_beta_m"]/norm, reduction="mean")
    return inverse_depth_pearson(predicted, measured, mask) +         (settings["metric_depth_weight"]/settings["pearson_weight"])*smooth


def with_binding(fn, **bindings):
    """Use the frozen function body and alter a local dependency for this invocation."""
    return FunctionType(fn.__code__, dict(fn.__globals__, **bindings), fn.__name__, fn.__defaults__, fn.__closure__)


def run(survey, initialization, output, original_t2, base_config_file, protocol_file):
    protocol = json.loads(protocol_file.read_text())
    settings = protocol["training"]
    if digest(base_config_file) != settings["base_protocol_sha256"]:
        raise ValueError("Historical T2 protocol changed")
    if digest(initialization / "T2.npz") != settings["base_t2_initialization_sha256"]:
        raise ValueError("Expected the exact historical T2 seed points")
    config = json.loads(base_config_file.read_text())
    if (config["depth_lambda"]["T2"] != settings["pearson_weight"] or
            config["seed"] != settings["seed"] or
            config["formal"] != {"width": settings["width"], "height": settings["height"],
                                 "steps": settings["optimizer_steps"], "sh_interval": 500}):
        raise ValueError("T3 must retain original T2 camera resolution and schedule")
    reference_settings = json.loads((original_t2 / "train/config.json").read_text())["training_settings"]
    loss = partial(metric_loss, settings=settings)
    original_loop_with_loss = with_binding(train, inverse_depth_pearson=loss)

    def verified_loop(data, out, folder, image, actual_settings):
        if actual_settings != reference_settings:
            raise ValueError("The original T2 training settings differ")
        original_loop_with_loss(data, out, folder, image, actual_settings)
        config_path = out / "config.json"
        trained = json.loads(config_path.read_text())
        trained.update(arm="T3",
                       original_depth_loss=trained["depth_loss"],
                       depth_loss="0.10 * inverse-depth Pearson + 0.20 * SmoothL1 on optical-z in meters",
                       metric_loss_settings=settings)
        dump(config_path, trained)

    runner = with_binding(fit, train=verified_loop)
    runner(survey, initialization, output, config, "T2", "formal")
    original_sequence = np.load(original_t2 / "train/frame_sequence.npy", allow_pickle=False)
    used_sequence = np.load(output / "train/frame_sequence.npy", allow_pickle=False)
    if not np.array_equal(original_sequence, used_sequence):
        raise ValueError("T3 training frame order differs from T2")
    scene_path = output / "export/scene.json"
    scene = json.loads(scene_path.read_text())
    scene["name"] = "T3 · RGB-D 3DGS with metric optical depth"
    dump(scene_path, scene)
    identity_path = output / "identity.json"
    identity = json.loads(identity_path.read_text())
    identity.update(arm="T3", t2_frame_sequence_identical=True,
                    t2_frame_sequence_sha256=digest(original_t2 / "train/frame_sequence.npy"),
                    t3_frame_sequence_sha256=digest(output / "train/frame_sequence.npy"),
                    metric_protocol_sha256=digest(protocol_file), original_training_config_sha256=digest(original_t2 / "train/config.json"))
    identity["export_sha256"]["scene.json"] = digest(scene_path)
    dump(identity_path, identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "initialization", "output", "original_t2", "base_config", "protocol"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.survey, args.initialization, args.output, args.original_t2, args.base_config, args.protocol)
