"""Pixel-only retrieval worker. Its stdin contains permuted RGB arrays, no labels."""
from pathlib import Path
import os
import sys

import numpy as np
import torch
from torch.nn.functional import normalize, interpolate
from torchvision.models import alexnet


class Extractor:
    def __init__(self):
        ckpt = Path(os.environ["TORCH_HOME"])/"hub/checkpoints/alexnet-owt-7be5be79.pth"
        net = alexnet(weights=None)
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        self.net = torch.nn.Sequential(net.features, net.avgpool).eval()
        self.center = torch.tensor([.485, .456, .406])[None, :, None, None]
        self.scale = torch.tensor([.229, .224, .225])[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, images):
        if images.dtype != np.uint8 or images.shape[1:] != (480, 640, 3):
            raise ValueError("Expected N native RGB8 frames")
        features = []
        for batch in torch.from_numpy(images).split(8):
            x = batch.permute(0, 3, 1, 2).float()/255.
            x = interpolate(x, size=(224,224), mode="bilinear", align_corners=False, antialias=True)
            y = self.net((x-self.center)/self.scale).flatten(1)
            features.append(normalize(y).numpy())
        f = np.concatenate(features) if len(images) else np.empty((0,9216), np.float32)
        np.testing.assert_allclose(np.linalg.norm(f, axis=1), 1, atol=2e-6)
        return f


def rank(q, gallery):
    # The scorer randomly assigns opaque gallery slots independently of query order.
    cosine = q @ gallery.T
    if not np.all(np.isfinite(cosine)):
        raise ValueError("Non-finite descriptors")
    order = np.argsort(-cosine, axis=1, kind="stable")
    return order, np.take_along_axis(cosine, order, axis=1)


def main():
    torch.manual_seed(13)
    torch.set_num_threads(3)
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    model = Extractor()
    queries = model(np.load(reader, allow_pickle=False))
    while reader.peek(1):
        gallery = np.load(reader, allow_pickle=False)
        g = model(gallery)
        # Extract again in a different order, including the last incomplete batch.
        permutation = np.random.default_rng(227).permutation(len(gallery))
        self_ranks, _ = rank(model(gallery[permutation]), g)
        correct = np.sum(self_ranks[:, 0] == permutation) if len(g) else 0
        for result in (*rank(queries, g), np.asarray([correct,len(g)])):
            np.save(writer, result, allow_pickle=False)


if __name__ == "__main__":
    main()
