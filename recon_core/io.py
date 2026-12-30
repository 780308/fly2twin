# SPDX-License-Identifier: Apache-2.0
"""File and RGB helpers shared by onboard and offline reconstruction."""
from pathlib import Path
import hashlib
import json
from functools import lru_cache


def load_json(path):
    return json.loads(Path(path).read_text())


def load_manifest(path):
    manifest = load_json(path)
    base = Path(path).resolve().parent
    if not isinstance(manifest, dict) or not isinstance(manifest.get('frames'), list):
        raise ValueError(f'Input manifest {path} requires a frames list')
    for row in manifest['frames']:
        if not isinstance(row, dict) or not isinstance(row.get('path'), str) or not row['path']:
            raise ValueError(f'Input manifest {path} needs an RGB path for each frame')
        row['path'] = str((base / Path(row['path']).expanduser()).resolve())
    return manifest


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(1024*1024):
            h.update(block)
    return h.hexdigest()


def image_loader(paths, *, ignore_orientation=False):
    @lru_cache(maxsize=32)
    def image(frame, width, height):
        import cv2
        path = paths[str(frame)]
        flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION if ignore_orientation else cv2.IMREAD_COLOR
        rgb = cv2.imread(str(path), flags)
        if rgb is None:
            raise ValueError(f'Cannot decode image: {path}')
        if rgb.shape[:2] != (height, width):
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    return image
