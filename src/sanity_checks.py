"""Quick checks that the pipeline measures what we think it measures.

    python -m src.sanity_checks
"""
import numpy as np
import timm
import torch

from . import attribution, config
from .data import load_images, mean_color, to_unit
from .masking import cover_patches
from .models import AttentionRecorder, create_model


def check(passed, message):
    print(("ok    " if passed else "FAIL  ") + message)
    return passed


def main():
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False  # full float32, so small finite differences are clean
    torch.backends.cudnn.allow_tf32 = False
    data = load_images("val")
    x = to_unit(data["images"][:16], device)
    fill = mean_color().view(1, 3, 1, 1).to(device)
    model = create_model(pretrained=True, seed=0, load_head=True, device=device)
    results = []

    cfg = timm.data.resolve_model_data_config(model.backbone)
    results.append(check(
        np.allclose(cfg["mean"], config.IMAGENET_MEAN) and np.allclose(cfg["std"], config.IMAGENET_STD)
        and cfg["interpolation"] == "bicubic",
        "our normalisation and interpolation match timm's config for these weights",
    ))
    print(f"info  crop ratio: ours {config.IMAGE_SIZE / config.RESIZE_SIZE:.3f} (DeiT paper), "
          f"timm default {cfg['crop_pct']}")

    with torch.no_grad(), AttentionRecorder(model) as recorder:
        logits = model(x)
    rows = recorder.cls_rows[11]
    results.append(check(tuple(rows.shape) == (16, 6, 197), f"last-block [CLS] attention has shape {tuple(rows.shape)}"))
    results.append(check(torch.allclose(rows.sum(-1), torch.ones_like(rows.sum(-1)), atol=1e-4),
                         "attention rows sum to 1"))

    # Patch 17 is row 1, column 3 of the 14x14 grid: pixel rows 16-31, columns 48-63.
    order = torch.arange(config.NUM_PATCHES, device=device).roll(-17).expand(16, -1)
    covered = cover_patches(x, order, 1, fill)
    expected = torch.zeros(config.IMAGE_SIZE, config.IMAGE_SIZE, dtype=torch.bool, device=device)
    expected[16:32, 48:64] = True
    changed = (covered != x).any(dim=1)
    results.append(check(not changed[:, ~expected].any(), "covering patch 17 changes nothing outside rows 16-31, cols 48-63"))
    results.append(check(torch.allclose(covered[:, :, 16:32, 48:64], fill.expand(16, 3, 16, 16)),
                         "patch 17 is filled with the mean colour"))
    marker = torch.zeros(1, 1, config.IMAGE_SIZE, config.IMAGE_SIZE, device=device)
    marker[..., 16:32, 48:64] = 1
    results.append(check(attribution.to_patches(marker)[0].sum(-1).nonzero().flatten().tolist() == [17],
                         "to_patches numbers patches the same way"))

    with torch.no_grad():
        unchanged = model(cover_patches(x, order, 0, fill))
    results.append(check(torch.allclose(unchanged, logits, atol=1e-5), "covering 0 patches leaves the logits unchanged"))
    results.append(check(torch.allclose(cover_patches(x, order, config.NUM_PATCHES, fill), fill.expand_as(x)),
                         "covering all 196 patches gives the plain mean-colour image"))

    target = logits.argmax(1)
    with torch.no_grad():
        z_x = logits.gather(1, target[:, None]).squeeze(1)
        z_b = model(fill.expand_as(x).contiguous()).gather(1, target[:, None]).squeeze(1)
    def ig_gap(steps):
        ig = attribution.integrated_gradients(model, x, target, fill, steps=steps)
        return ((ig.sum(dim=(1, 2, 3)) - (z_x - z_b)).abs() / (z_x - z_b).abs()).median().item()

    print(f"info  Integrated Gradients completeness with 32 steps: median relative gap {ig_gap(32):.3f}")
    gap = ig_gap(config.IG_STEPS)
    results.append(check(gap < 0.05, f"Integrated Gradients completeness with {config.IG_STEPS} steps "
                                     f"(our setting): median relative gap {gap:.3f}"))

    # Gradient x (input - mean) is the first-order estimate of the logit drop when one patch moves
    # toward the mean colour. It should match a small move; covering the whole patch is far from small.
    x4, t4 = x[:4], target[:4]
    predicted = attribution.grad_x_input_scores(model, x4, t4, fill)
    for step in (0.01, 1.0):
        actual = torch.empty_like(predicted)
        with torch.no_grad():
            for p in range(config.NUM_PATCHES):
                only_p = torch.full((4, config.NUM_PATCHES), p, device=device)
                moved = cover_patches(x4, only_p, 1, x4 + step * (fill - x4))
                actual[:, p] = z_x[:4] - model(moved).gather(1, t4[:, None]).squeeze(1)
        r = torch.corrcoef(torch.stack([step * predicted.flatten(), actual.flatten()]))[0, 1].item()
        scale = (actual.abs().mean() / (step * predicted).abs().mean()).item()
        if step < 1:
            results.append(check(r > 0.9 and 0.8 < scale < 1.25,
                                 f"gradient matches a finite difference (one patch moved 1% toward the mean "
                                 f"colour): r = {r:.2f}, size ratio {scale:.2f}"))
        else:
            print(f"info  gradient x (input - mean) vs. the drop from covering one whole patch: r = {r:.2f}")

    print("\nall checks passed" if all(results) else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
