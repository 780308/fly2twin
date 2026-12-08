"""Per-frame inverse-depth Pearson for the single frozen G3 treatment."""

def weighted_inverse_depth_pearson(rendered, prior, mask, weight):
    x = rendered[mask].clamp_min(1e-6).reciprocal()
    y = prior[mask].reciprocal()
    w = weight[mask]
    if x.numel() < 2:
        raise ValueError("Pearson loss needs at least two valid pixels")
    total = w.sum()
    x = x - (w * x).sum() / total
    y = y - (w * y).sum() / total
    cov = (w * x * y).sum()
    variance = (w * x.square()).sum() * (w * y.square()).sum()
    return 1 - cov / variance.sqrt().clamp_min(1e-12)
