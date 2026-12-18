"""Do the high-norm tokens ("registers", Darcet et al., 2024) survive covering?

The explanation of the weak start of the attention curve is that the most-attended patches are
registers: the model writes a summary of the image into them, so their own pixels hardly matter.
If so, a register covered with the mean colour should still be a register: the model keeps using
that position as scratch space. This script covers the top-k patches of a ranking and compares the
high-norm tokens before and after.

    python -m src.registers --run pretrained_test
"""
import argparse

import numpy as np
import pandas as pd
import torch

from . import attribution, config
from .data import load_images, mean_color, to_unit
from .masking import cover_patches
from .metrics import bootstrap_mean_ci
from .models import create_model

BUDGETS = (10, 20, 49)  # 5%, 10% and 25% of the 196 patches


@torch.no_grad()
def norms_and_attention(model, x):
    return attribution.token_norm_scores(model, x), attribution.attention_scores(model, x)


def ratio(numerator, denominator):
    """Per-image ratio; NaN where the denominator is zero (the image is left out of the mean)."""
    numerator, denominator = numerator.float(), denominator.float()
    return torch.where(denominator > 0, numerator / denominator.clamp(min=1), torch.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="pretrained_test")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    raw = np.load(config.RAW_DIR / f"{args.run}.npz")
    if str(raw["model"]) != "pretrained":
        raise ValueError("registers are only examined in the pretrained model")
    split, n = str(raw["split"]), len(raw["indices"])
    device = "cuda"
    model = create_model(pretrained=True, load_head=True, device=device)
    images = load_images(split)["images"][:n]
    fill = mean_color().view(1, 3, 1, 1).to(device)
    orders = {
        "attention": torch.from_numpy(raw["scores_attention"]).argsort(dim=1, descending=True),
        "random": attribution.random_scores(n, 0).argsort(dim=1),  # the same order as random_0
    }

    per_image = {}  # (ranking, k) -> {statistic: (N,) tensor}
    for start in range(0, n, args.batch_size):
        sl = slice(start, min(start + args.batch_size, n))
        x = to_unit(images[sl], device)
        norm0, _ = norms_and_attention(model, x)
        reg0 = attribution.register_mask(norm0)
        for name, order in orders.items():
            order = order[sl].to(device)
            for k in BUDGETS:
                covered = torch.zeros_like(reg0).scatter_(1, order[:, :k], True)
                norm1, attn1 = norms_and_attention(model, cover_patches(x, order, k, fill))
                reg1 = attribution.register_mask(norm1)
                stats = {
                    "registers_before": reg0.sum(1).float(),
                    "registers_after": reg1.sum(1).float(),
                    # registers that were covered: how many of them are still registers afterwards
                    "covered_registers": (reg0 & covered).sum(1).float(),
                    "covered_still_register": ratio((reg0 & covered & reg1).sum(1), (reg0 & covered).sum(1)),
                    # registers afterwards that were not registers before
                    "new_register_share": ratio((reg1 & ~reg0).sum(1), reg1.sum(1)),
                    # last-layer attention the registers receive after covering
                    "attention_on_registers_after": (attn1 * reg1).sum(1) / attn1.sum(1),
                }
                for stat, values in stats.items():
                    per_image.setdefault((name, k), {}).setdefault(stat, []).append(values.cpu())

    rows = []
    for (name, k), stats in per_image.items():
        row = {"ranking": name, "k": k}
        for stat, chunks in stats.items():
            values = torch.cat(chunks).numpy()
            values = values[~np.isnan(values)]
            mean, lo, hi = bootstrap_mean_ci(values)
            row.update({stat: mean, f"{stat}_lo": lo, f"{stat}_hi": hi, f"{stat}_n": len(values)})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / f"registers_{args.run}.csv", index=False)
    columns = ["ranking", "k", "registers_before", "registers_after", "covered_registers",
               "covered_still_register", "new_register_share", "attention_on_registers_after"]
    print(f"{args.run}: high-norm tokens (norm > {config.REGISTER_RATIO} x median) before and after covering")
    print(table[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
