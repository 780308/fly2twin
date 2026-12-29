"""Run pixel-only singleton retrieval and serialize its timings only."""

from time import perf_counter_ns


SCRIPT_ENTERED = perf_counter_ns()

import sys

import numpy as np
import torch


def read_images(stream):
    images = np.load(stream, allow_pickle=False)
    if not isinstance(images, np.ndarray) or images.dtype != np.uint8 or images.shape[1:] != (480, 640, 3):
        raise ValueError("Expected anonymous RGB8 frames with shape (N, 480, 640, 3)")
    return images


def get_model(method):
    if method == "AlexNet":
        from blind import Extractor

        torch.manual_seed(13)
        torch.set_num_threads(3)
        return Extractor
    if method == "NetVLAD":
        from vpr import CPU_THREADS, load_model

        torch.set_num_threads(CPU_THREADS)
        torch.set_num_interop_threads(1)
        return load_model
    raise ValueError(f"Unknown descriptor: {method}")


def netvlad_encoder(model):
    from vpr import extract

    def encode(images):
        desc, _ = extract(model, images)
        return desc

    return encode


def alexnet_dot(query, gallery):
    return (query @ gallery.T)[0]


def netvlad_dot(query, gallery):
    return torch.einsum("id,jd->ij", query, gallery).numpy()[0]


@torch.inference_mode()
def main(method):
    create_model = get_model(method)
    setup_done = perf_counter_ns()
    stream = sys.stdin.buffer
    query = read_images(stream)
    gallery = read_images(stream)
    if stream.read(1):
        raise ValueError("Unexpected trailing input")
    input_done = perf_counter_ns()
    model = create_model()
    model_done = perf_counter_ns()

    if method == "AlexNet":
        encode, dot = model, alexnet_dot
    else:
        encode, dot = netvlad_encoder(model), netvlad_dot
    gallery_features = encode(gallery)
    gallery_done = perf_counter_ns()

    samples = np.empty((len(query), 4), dtype=np.float64)
    for i in range(len(query)):
        started = perf_counter_ns()
        feature = encode(query[i:i+1])
        feature_done = perf_counter_ns()
        scores = dot(feature, gallery_features)
        score_done = perf_counter_ns()
        np.argsort(-scores, kind="stable")[:5]
        sort_done = perf_counter_ns()
        samples[i] = (feature_done - started, score_done - feature_done,
                      sort_done - score_done, sort_done - started)

    setup = np.array([setup_done - SCRIPT_ENTERED, input_done - setup_done,
                      model_done - input_done, gallery_done - model_done], dtype=np.float64)
    np.save(sys.stdout.buffer, setup / 1e9, allow_pickle=False)
    np.save(sys.stdout.buffer, samples / 1e9, allow_pickle=False)


if __name__ == "__main__":
    main(sys.argv[1])
