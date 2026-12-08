# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from recon_core.io import digest, dump, image_loader, load_json, load_manifest

__all__ = ["digest", "dump", "image_loader", "load_json", "load_manifest", "stage_manifest"]


def stage_manifest(root):
    """Frame manifest of a run: the pose stage rewrites it when its provider drops frames, otherwise prepare's stands."""
    path = Path(root) / 'pose/manifest.json'
    return load_json(path if path.exists() else Path(root) / 'prepare/manifest.json')
