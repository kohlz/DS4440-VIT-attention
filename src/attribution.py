"""Patch scores used to rank the 196 patches. A higher score means the patch is covered earlier."""
import torch

from . import config
from .models import AttentionRecorder


def to_patches(t):
    """(B, C, 224, 224) -> (B, 196, C*16*16). Patch i*14 + j covers rows 16i..16i+15 and columns
    16j..16j+15: the same row-major order timm uses for its patch tokens."""
    b, c = t.shape[:2]
    g, p = config.GRID_SIZE, config.PATCH_SIZE
    return t.reshape(b, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, c * p * p)


@torch.no_grad()
def attention_scores(model, x, layer=-1):
    """[CLS] -> patch attention in one block (default: the last), averaged over heads: (B, 196)."""
    with AttentionRecorder(model, layers=[layer]) as recorder:
        model(x)
    (rows,) = recorder.cls_rows.values()
    return rows[:, :, 1:].mean(dim=1)


@torch.no_grad()
def rollout_scores(model, x):
    """Attention rollout (Abnar & Zuidema, 2020): multiply the head-averaged attention of all
    blocks, modelling the residual connection as (A + I) / 2, and read the [CLS] row."""
    with AttentionRecorder(model, keep_full=True) as recorder:
        model(x)
    rollout = None
    for i in sorted(recorder.full):
        attn = recorder.full[i]
        attn = 0.5 * attn + 0.5 * torch.eye(attn.shape[-1], device=attn.device)
        attn = attn / attn.sum(dim=-1, keepdim=True)
        rollout = attn if rollout is None else attn @ rollout
    return rollout[:, 0, 1:]


def target_logit_grad(model, x, target):
    """Gradient of the raw logit of class `target` with respect to the image."""
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        logits = model(x)
        (grad,) = torch.autograd.grad(logits.gather(1, target[:, None]).sum(), x)
    return grad


def gradient_scores(model, x, target):
    """Vanilla gradient (Simonyan et al., 2014): L2 norm of dz_c/dx inside each patch."""
    return to_patches(target_logit_grad(model, x, target)).norm(dim=-1)


def grad_x_input_scores(model, x, target, baseline):
    """Gradient x (input - baseline), summed inside each patch. With the mean colour as the baseline,
    this is the first-order estimate of how much z_c drops when that patch alone is covered. Signed."""
    grad = target_logit_grad(model, x, target)
    return to_patches(grad * (x - baseline)).sum(dim=-1)


def integrated_gradients(model, x, target, baseline, steps=config.IG_STEPS):
    """Integrated Gradients (Sundararajan et al., 2017) along the straight path from the mean-colour
    image to x, per pixel (midpoint rule). They sum to about z_c(x) - z_c(baseline) (completeness)."""
    total = torch.zeros_like(x)
    for k in range(steps):
        alpha = (k + 0.5) / steps
        total += target_logit_grad(model, baseline + alpha * (x - baseline), target)
    return (x - baseline) * total / steps


def integrated_gradients_scores(model, x, target, baseline, steps=config.IG_STEPS):
    """Integrated Gradients summed inside each patch. Signed."""
    return to_patches(integrated_gradients(model, x, target, baseline, steps)).sum(dim=-1)


def random_scores(n, seed):
    """Uniform random scores (n, 196) on the CPU, reproducible from `seed`."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(n, config.NUM_PATCHES, generator=generator)
