"""Server-only reviewer utilities. No phase XVI production functions."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent / 'fly2twin_work'
R = WORK / 'phase16_localization_retrieval'
OLD = WORK / 'phase15_task_real2sim/room'
PREP = OLD / 'prep_001'
LIST = PREP / 'lists'
CAP = PREP / 'capture_001'
Q = CAP / 'confirm'
W = CAP / 'gallery_low'
A = OLD / 'build_001/observe/M90/gallery'
SCENE = OLD / 'build_001/package/M90/scene'
NEW = R / 'room/geometry_holdout_001'
EVIDENCE = REPO / 'study/phase16/evidence'
K = np.asarray([[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]])


def read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def sha(path):
    if path.is_symlink():
        raise ValueError(f'Unexpected symlink {path}')
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def rows(path):
    data = read(path)['frames']
    mapped = {row['id']: row for row in data}
    assert len(mapped) == len(data), path
    return mapped


def rgb(path, name):
    with Image.open(path/'rgb'/(name+'.png')) as image:
        assert image.mode == 'RGB' and image.size == (640, 480)
        return np.array(image)


def z(path, name):
    return np.load(path/'z'/(name+'.npy'), allow_pickle=False)


def publish(name, data):
    out = EVIDENCE/'review/independent'/(name+'.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if out.exists():
        assert out.read_text() == blob, f'Refusing to replace {out}'
    else:
        out.write_text(blob)
    print(out.name, sha(out), flush=True)


def errors(candidate, truth):
    a, b = np.asarray(candidate), np.asarray(truth)
    shift = np.linalg.norm(a[:3, 3]-b[:3, 3])
    cosine = np.clip((np.sum(a[:3, :3]*b[:3, :3])-1)/2, -1, 1)
    return float(shift), float(np.degrees(np.arccos(cosine)))


def correct(attempt, truth):
    if attempt['status'] != 'SOLVED':
        return False
    d, a = errors(attempt['estimate_c2w'], truth)
    return d <= .5 and a <= 30
