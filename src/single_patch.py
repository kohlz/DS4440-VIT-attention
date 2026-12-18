"""How much does a single patch matter, and can the rankings predict it?

Uses the occlusion scores of `<model>_<split>_occlusion` (the measured drop in the predicted class's
raw logit when one patch alone is masked), so it runs after that deletion run:

    python -m src.single_patch --split test

1. Size of single-patch effects: mean drop over all patches, and the largest drop per image.
2. Correlation (over all image x patch pairs) between each ranking's scores and the measured drop.
3. Gradient x (input - mean) is a first-order estimate of that drop. On the first --n images it is
   compared with a finite difference: one patch moved 1% of the way to the mean colour.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from . import attribution, config
from .data import load_images, mean_color, to_unit
from .masking import cover_patches
from .models import create_model


def pearson(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


@torch.no_grad()
def single_patch_drops(model, x, target, fill_image):
    """(B, 196): drop in z_c when one patch at a time is replaced by the same patch of `fill_image`."""
    z = model(x).gather(1, target[:, None])[:, 0]
    drops = torch.empty(x.shape[0], config.NUM_PATCHES, device=x.device)
    for p in range(config.NUM_PATCHES):
        only_p = torch.full((x.shape[0], 1), p, device=x.device)
        drops[:, p] = z - model(cover_patches(x, only_p, 1, fill_image)).gather(1, target[:, None])[:, 0]
    return drops


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--n", type=int, default=64, help="images for the finite-difference check")
    args = parser.parse_args()

    run = f"pretrained_{args.split}_occlusion"
    raw = np.load(config.RAW_DIR / f"{run}.npz")
    drop = raw["scores_occlusion"]  # (N, 196), measured drop when that patch alone is masked
    clean_z = raw["clean_logits"][np.arange(len(drop)), raw["target"]]
    rows = [
        {"statistic": "images", "value": len(drop)},
        {"statistic": "mean single-patch drop", "value": drop.mean()},
        {"statistic": "largest single-patch drop per image (mean)", "value": drop.max(1).mean()},
        {"statistic": "clean logit of the predicted class (mean)", "value": clean_z.mean()},
    ]
    names = {"attention": "attention", "gradient_from_pretrained": "vanilla gradient",
             "grad_x_input_from_pretrained": "gradient x (input - mean)",
             "integrated_gradients_from_pretrained": "integrated gradients"}
    for key, name in names.items():
        rows.append({"statistic": f"r(score, single-patch drop): {name}", "value": pearson(raw[f"scores_{key}"], drop)})

    # finite-difference check of Gradient x (input - mean) on the first n images
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False  # full float32, so small differences are clean
    torch.backends.cudnn.allow_tf32 = False
    model = create_model(pretrained=True, load_head=True, device=device)
    x = to_unit(load_images(args.split)["images"][:args.n], device)
    target = torch.from_numpy(raw["target"][:args.n]).to(device)
    fill = mean_color().view(1, 3, 1, 1).to(device)
    predicted = attribution.grad_x_input_scores(model, x, target, fill).cpu().numpy()
    for step in (0.01, 1.0):
        actual = single_patch_drops(model, x, target, x + step * (fill - x)).cpu().numpy()
        rows.append({"statistic": f"r(gradient x input, drop), patch moved {step:.0%} to the mean colour, "
                                  f"first {args.n} images", "value": pearson(step * predicted, actual)})
        rows.append({"statistic": f"size ratio |drop| / |prediction|, moved {step:.0%}",
                     "value": float(np.abs(actual).mean() / np.abs(step * predicted).mean())})

    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / f"single_patch_pretrained_{args.split}.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
