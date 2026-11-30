"""Public Truck data endpoints shared by download and inventory tools."""

INRIA = 'https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip'
GOOGLE = 'https://drive.usercontent.google.com/download'
OFFICIAL_GT_BUNDLE = 'https://drive.google.com/file/d/1UoKPiUUsKa0AVHFOrnMRhc5hFngjkE-t/view'
FILES = {
    'tandt_db.zip': None,
    'Truck.mp4': ('0B-ePgl6HF260aVVZMzhSdVc5Njg', '0-QYlGb_jIaM7Kq8NQQYZuyA'),
    'Truck.zip': ('0B-ePgl6HF260NEw3OGN4ckF0dnM', '0-uYzL1Ga_EW1Ck0o-msT7Sg'),
    'Truck.ply': ('0B-ePgl6HF260NlB1MXF1ZUs0c0U', '0-W5oFSFe8Ga-k5wGuqYWxAg'),
    'Truck_COLMAP.ply': ('1BG1A3__pJ0B4vsVKOdHdLXIv7j4PutTf', ''),
    'Truck_COLMAP_SfM.log': ('1uItQhBS5Uiwgdo5xLshHiTJZddX9c3Za', ''),
    'Truck_trans.txt': ('148ahz6l5c5OV3-VnLJ4sF5gJfLdoIxCt', ''),
    'Truck.json': ('1syfQomvqAqV-5jKvhT2r6CIPZy9tQd5V', ''),
    'Truck_mapping_reference.txt': ('', ''),
    'image_sets_md5.chk': ('0B-ePgl6HF260dE5zR3FhQmxVbHc', ''),
    'video_set_md5.chk': ('0B-ePgl6HF260M2h5Q3o1bGdpc1U', ''),
}

OBSERVED_BYTES = {
    'tandt_db.zip': 682628995, 'Truck.mp4': 2957849084, 'Truck.zip': 380210369,
    'Truck.ply': 411666453, 'Truck_COLMAP.ply': 172224275, 'Truck_COLMAP_SfM.log': 63753,
    'Truck_trans.txt': 408, 'Truck.json': 631, 'Truck_mapping_reference.txt': 2120,
    'video_set_md5.chk': 972,
}


def read_official_mapping(path):
    rows = [row for row in path.read_text().splitlines() if row.strip()]
    samples, source_frames = map(int, rows[:2])
    pairs = [tuple(map(int, row.split())) for row in rows[2:]]
    if len(pairs) != samples or any(len(pair) != 2 or pair[0] != i for i, pair in enumerate(pairs)):
        raise ValueError(f'Invalid sample ordering in {path}')
    raw = [frame for _, frame in pairs]
    if not raw or raw[0] < 0 or raw[-1] >= source_frames or any(a >= b for a, b in zip(raw, raw[1:])):
        raise ValueError(f'Invalid source video index in {path}')
    return raw, source_frames
