#!/usr/bin/env python3
"""Exercise CUDA, the gsplat renderer, and its gradients with two Gaussians."""

import importlib.util
import json
import os
from pathlib import Path
import time

import gsplat
from gsplat.rendering import rasterization
import torch


def main():
    started = time.monotonic()
    extension = os.environ.get("E00_GSPLAT_CUDA_SO")
    if extension:
        spec = importlib.util.spec_from_file_location("gsplat_cuda", extension)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        gsplat.csrc = module
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")
    a = torch.arange(4096, dtype=torch.float32, device=device).reshape(64, 64)
    total = float((a @ torch.eye(64, device=device)).sum())
    assert total == 8386560, total
    means = torch.tensor([[-0.20, 0, 2], [0.22, 0.02, 2]], device=device, requires_grad=True)
    quats = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]], device=device, requires_grad=True)
    scales = torch.full((2, 3), 0.12, device=device, requires_grad=True)
    opacities = torch.full((2,), 0.8, device=device, requires_grad=True)
    colors = torch.tensor([[1.0, 0.15, 0.1], [0.1, 0.25, 1.0]], device=device, requires_grad=True)
    view = torch.eye(4, device=device)[None]
    intrinsics = torch.tensor([[[36.0, 0, 16], [0, 36.0, 16], [0, 0, 1]]], device=device)
    render, alpha, _ = rasterization(means, quats, scales, opacities, colors, view, intrinsics, 32, 32)
    assert tuple(render.shape) == (1, 32, 32, 3)
    assert float(alpha.detach().max()) > 0
    loss = render.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    grads = {}
    for name, tensor in zip(("means", "quats", "scales", "opacities", "colors"),
                            (means, quats, scales, opacities, colors), strict=True):
        assert tensor.grad is not None and bool(torch.isfinite(tensor.grad).all())
        grads[name] = float(tensor.grad.norm())
    assert grads["means"] > 0 and grads["colors"] > 0
    artifacts = Path(os.environ["E00_ARTIFACT_DIR"])
    pixels = (render[0].detach().clamp(0, 1) * 255).to(torch.uint8).contiguous().cpu().numpy().tobytes()
    (artifacts / "two_gaussians.ppm").write_bytes(b"P6\n32 32\n255\n" + pixels)
    record = {
        "device": torch.cuda.get_device_name(), "compute_capability": torch.cuda.get_device_capability(),
        "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "gsplat": gsplat.__version__, "gsplat_path": gsplat.__file__, "gsplat_cuda_extension": extension, "tensor_sum": total,
        "render_shape": list(render.shape), "alpha_max": float(alpha.detach().max()),
        "loss": float(loss.detach()), "gradient_norms": grads,
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (artifacts / "gpu_probe.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    # Keep the initialized CUDA context alive through several nvidia-smi samples.
    time.sleep(float(os.environ.get("E00_GPU_SAMPLE_HOLD_SECONDS", "3")))


if __name__ == "__main__":
    main()
