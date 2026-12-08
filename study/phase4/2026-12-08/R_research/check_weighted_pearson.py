"""CPU parity and derivative checks for the original and weighted loss."""

import numpy as np
import torch

from recon.gaussian.losses import inverse_depth_pearson
from weighted_pearson import weighted_inverse_depth_pearson


def check():
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([.7, 1.2, 2.5, 4.4, 3.2, 2.7], dtype=dtype, requires_grad=True)
        y = torch.tensor([.9, 1.5, 1.8, 5.4, 2.9, 3.0], dtype=dtype)
        mask = torch.tensor([True, True, False, True, True, True])
        old = inverse_depth_pearson(x, y, mask)
        go = torch.autograd.grad(old, x)[0]
        weighted = weighted_inverse_depth_pearson(x, y, mask, mask.to(dtype))
        gw = torch.autograd.grad(weighted, x)[0]
        torch.testing.assert_close(weighted, old)
        torch.testing.assert_close(gw, go, rtol=5e-6, atol=1e-8)
        uniform_half = weighted_inverse_depth_pearson(x, y, mask, mask.to(dtype) * .5)
        torch.testing.assert_close(uniform_half, weighted)
        weights = torch.tensor([.5, 1., 0., .5, 1., 1.], dtype=dtype)
        assert torch.equal(weights > 0, mask)
        got = weighted_inverse_depth_pearson(x, y, mask, weights)
        gg = torch.autograd.grad(got, x)[0]
        assert gg[~mask].eq(0).all().item() and torch.isfinite(gg).all().item()
        n = mask.numpy()
        v, w = (1 / x.detach().numpy())[n], weights[n].numpy()
        z = (1 / y.numpy())[n]
        v = v - np.average(v, weights=w)
        z = z - np.average(z, weights=w)
        expect = 1 - np.sum(w * v * z) / np.sqrt(np.sum(w * v ** 2) * np.sum(w * z ** 2))
        np.testing.assert_allclose(got.detach().numpy(), expect, atol=1e-7)
        if dtype == torch.float64:
            assert torch.autograd.gradcheck(lambda depth: weighted_inverse_depth_pearson(depth, y, mask, weights),
                                            (x,), atol=1e-6)
        print(dtype, "unit loss/gradient and uniform scaling parity, weighted closed form, zero gradient off-domain")
    print("FP64 weighted finite differences passed")


if __name__ == "__main__":
    check()
