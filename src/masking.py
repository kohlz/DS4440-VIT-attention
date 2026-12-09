"""Covering patches with the mean colour."""
import torch

from . import config


def patch_counts(fractions):
    """Fractions of the 196 patches -> numbers of patches."""
    return [int(round(f * config.NUM_PATCHES)) for f in fractions]


def cover_patches(x, order, k, fill):
    """Cover the first k patches listed in `order` (B, 196) with `fill` (1, 3, 1, 1).
    `x` holds images in [0, 1], shape (B, 3, 224, 224)."""
    if k == 0:
        return x
    b = x.shape[0]
    g, p = config.GRID_SIZE, config.PATCH_SIZE
    covered = torch.zeros(b, config.NUM_PATCHES, dtype=torch.bool, device=x.device)
    covered.scatter_(1, order[:, :k], True)
    covered = covered.view(b, 1, g, 1, g, 1).expand(b, 1, g, p, g, p).reshape(b, 1, g * p, g * p)
    return torch.where(covered, fill, x)
