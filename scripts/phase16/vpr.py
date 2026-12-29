"""Run the frozen hloc NetVLAD retriever on two anonymous RGB arrays.

Stdin takes query and gallery NPY arrays. Stdout returns the score matrix,
query and gallery descriptors, five timings, and time per query image.
"""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch


IMAGE_SHAPE = (480, 640, 3)
DESCRIPTOR_DIM = 4096
MODEL_NAME = "VGG16-NetVLAD-Pitts30K"
CPU_THREADS = 4


def read_images(stream):
    images = np.load(stream, allow_pickle=False)
    if not isinstance(images, np.ndarray):
        raise ValueError("Expected an NPY array")
    if images.dtype != np.uint8 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError("Expected N × 480 × 640 × 3 uint8 RGB")
    return images


def load_model():
    from hloc.extractors.netvlad import NetVLAD

    checkpoint = Path(torch.hub.get_dir()) / "netvlad" / f"{MODEL_NAME}.mat"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Mount the hloc checkpoint read-only at {checkpoint}")
    return NetVLAD({"model_name": MODEL_NAME, "whiten": True}).eval().cpu()


def extract(model, images):
    descriptors = torch.empty((len(images), DESCRIPTOR_DIM), dtype=torch.float32)
    seconds = np.empty(len(images), dtype=np.float64)
    for index, rgb in enumerate(images):
        start = perf_counter()
        # hloc ImageDataset keeps RGB and only downsizes the long edge above 1024 px.
        chw = rgb.astype(np.float32).transpose((2, 0, 1)) / 255.0
        batch = torch.from_numpy(chw).contiguous().unsqueeze(0)
        descriptors[index] = model({"image": batch})["global_descriptor"][0]
        seconds[index] = perf_counter() - start
    return descriptors, seconds


@torch.inference_mode()
def main():
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    queries = read_images(sys.stdin.buffer)
    gallery = read_images(sys.stdin.buffer)

    start = perf_counter()
    model = load_model()
    loaded = perf_counter()
    gallery_desc, _ = extract(model, gallery)
    gallery_done = perf_counter()
    query_desc, query_seconds = extract(model, queries)
    queries_done = perf_counter()
    # The official whitened embeddings are L2-normalized, so dot product is cosine.
    scores = torch.einsum("id,jd->ij", query_desc, gallery_desc)
    timings = np.array([
        loaded - start,
        gallery_done - loaded,
        queries_done - gallery_done,
        perf_counter() - queries_done,
        0.0,
    ], dtype=np.float64)

    for array in (scores.numpy(), query_desc.numpy(), gallery_desc.numpy(), timings, query_seconds):
        np.save(sys.stdout.buffer, array, allow_pickle=False)


if __name__ == "__main__":
    main()
