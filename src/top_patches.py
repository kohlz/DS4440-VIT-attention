"""Where do the top-ranked patches lie? Two possible reasons why covering the most-attended patches
hurts less than covering random ones at small budgets:

1. They lie on the background. Measured with the Oxford-IIIT Pet trimaps: the share of each patch
   that belongs to the pet (pet or its outline).
2. They are high-norm tokens that the model uses as scratch space ("registers", Darcet et al.,
   2024). Measured by the norm of each patch token entering the last block, which is what the
   last-layer attention reads.

    python -m src.top_patches --run pretrained_val
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm

from . import config
from .data import load_images, to_unit
from .metrics import bootstrap_mean_ci
from .models import create_model

BUDGETS = (10, 20, 49)  # 5%, 10% and 25% of the 196 patches

# The masks get the same resize and crop as the images, with nearest-neighbour interpolation.
MASK_TRANSFORM = transforms.Compose([
    transforms.Resize(config.RESIZE_SIZE, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(config.IMAGE_SIZE),
])


def pet_share(split, indices):
    """(N, 196): the share of each patch covered by the pet. Trimap values: 1 pet, 2 background,
    3 outline; the outline counts as pet."""
    dataset = OxfordIIITPet(config.DATA_DIR, split="test" if split == "test" else "trainval",
                            target_types="segmentation", download=False)
    g, p = config.GRID_SIZE, config.PATCH_SIZE
    out = np.empty((len(indices), config.NUM_PATCHES))
    for row, index in enumerate(tqdm(indices, desc="trimaps")):
        trimap = np.asarray(MASK_TRANSFORM(Image.open(dataset._segs[index])))
        pet = (trimap != 2).astype(np.float64)
        out[row] = pet.reshape(g, p, g, p).mean(axis=(1, 3)).reshape(-1)
    return out


@torch.no_grad()
def token_norms(model, images, device, batch_size=128):
    """(N, 196): the L2 norm of each patch token entering the last block."""
    last = model.backbone.blocks[-1]
    norms = []
    for start in range(0, len(images), batch_size):
        captured = {}
        handle = last.register_forward_pre_hook(lambda module, args: captured.update(tokens=args[0]))
        try:
            model(to_unit(images[start:start + batch_size], device))
        finally:
            handle.remove()
        norms.append(captured["tokens"][:, 1:].norm(dim=-1).float().cpu())
    return torch.cat(norms).numpy()


def within_image_rank(values):
    """Rank of every patch within its image, scaled to [0, 1] (1 = largest)."""
    return values.argsort(axis=1).argsort(axis=1) / (values.shape[1] - 1)


def spearman_rows(a, b):
    ra, rb = within_image_rank(a), within_image_rank(b)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    return (ra * rb).sum(axis=1) / np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="pretrained_val")
    args = parser.parse_args()

    raw = dict(np.load(config.RAW_DIR / f"{args.run}.npz"))
    split, model_name = str(raw["split"]), str(raw["model"])
    n = len(raw["indices"])
    pet = pet_share(split, raw["indices"].tolist())

    device = "cuda"
    model = create_model(pretrained=model_name == "pretrained",
                         seed=0 if model_name == "pretrained" else int(model_name.rsplit("seed", 1)[1]),
                         load_head=True, device=device)
    images = load_images(split)["images"][:n]
    norm = token_norms(model, images, device)
    norm_rank = within_image_rank(norm)

    methods = [k[len("scores_"):] for k in raw if k.startswith("scores_")]
    orders = {m: (-raw[f"scores_{m}"]).argsort(axis=1) for m in methods}
    orders["attention_low"] = raw["scores_attention"].argsort(axis=1)
    rows = []
    for k in BUDGETS:
        mean, lo, hi = bootstrap_mean_ci(pet.mean(axis=1))
        rows.append({"method": "all patches (= random)", "k": k, "pet_share": mean, "pet_lo": lo, "pet_hi": hi,
                     "norm_rank": 0.5})
        for m, order in orders.items():
            top = order[:, :k]
            mean, lo, hi = bootstrap_mean_ci(np.take_along_axis(pet, top, axis=1).mean(axis=1))
            rows.append({"method": m, "k": k, "pet_share": mean, "pet_lo": lo, "pet_hi": hi,
                         "norm_rank": np.take_along_axis(norm_rank, top, axis=1).mean()})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / f"top_patches_{args.run}.csv", index=False)
    print(f"{args.run}: share of the top-k patches that is pet, and their mean norm rank (0 lowest, 1 highest)")
    print(table.round(3).to_string(index=False))

    rho = spearman_rows(raw["scores_attention"], norm)
    ratio = norm.max(axis=1) / np.median(norm, axis=1)
    print(f"\nSpearman(attention, token norm) per image: mean {rho.mean():.3f}")
    print(f"largest / median token norm per image: median {np.median(ratio):.2f}, 95th percentile "
          f"{np.percentile(ratio, 95):.2f}")
    np.savez(config.RAW_DIR / f"top_patches_{args.run}.npz", pet_share=pet, token_norm=norm)


if __name__ == "__main__":
    main()
