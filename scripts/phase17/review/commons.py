"""Independent reviewer I/O. No production estimator or scorer imports."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

K = np.array([[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]])


def sha(path):
    with Path(path).open('rb') as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def array_sha(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def fingerprint(data):
    return sha256(json.dumps(data, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    data = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f'Sealed file differs at {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    with tmp.open('x') as f:
        f.write(data)
    tmp.rename(path)
