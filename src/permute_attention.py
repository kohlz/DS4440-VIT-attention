"""What happens if the attention weights are permuted? (Jain & Wallace, 2019, "Attention is not
Explanation", for a Vision Transformer.)

The deletion test changes the image and keeps the model. This test does the opposite: it keeps the
image and changes the attention of one block while the model runs, then measures how much the
output moves. If the [CLS] attention map really says which patches the model relies on, giving
those weights to other patches should change the output a lot.

Interventions, each in one block at a time (the other blocks run normally):

    permute                 the [CLS] query row: the weights on the 196 patch keys are shuffled
                            (one shuffle per image, shared by the 6 heads; the [CLS]-to-[CLS] weight
                            stays). This is the attention used as the explanation in the deletion test.
    permute_keep_high_norm  the same, but the high-norm tokens entering this block (norm above
                            config.REGISTER_RATIO x median) keep their weights; only the others move.
    uniform                 the [CLS] row's patch weights replaced by their mean (same total).
    permute_all_rows        every query row (all 197 tokens) shuffled with the same per-image shuffle.

In the last block only the [CLS] row reaches the output, so there `permute` and
`permute_all_rows` are the same intervention.

    python -m src.permute_attention --split test
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from . import attribution, config
from .data import load_images, to_unit
from .metrics import bootstrap_mean_ci, softmax
from .models import AttentionRecorder, create_model

MODES = ("permute", "permute_keep_high_norm", "uniform", "permute_all_rows")


class AttentionIntervention:
    """Changes the attention probabilities of block `layer` while the model runs."""

    def __init__(self, model, layer, mode, seed):
        self.block = model.backbone.blocks[layer]
        self.mode, self.seed = mode, seed
        self.handles, self.high_norm = [], None

    def __enter__(self):
        self.handles = [self.block.register_forward_pre_hook(self._tokens),
                        self.block.attn.attn_drop.register_forward_hook(self._change)]
        return self

    def __exit__(self, *exc_info):
        for handle in self.handles:
            handle.remove()
        return False

    def _tokens(self, module, args):
        self.high_norm = attribution.register_mask(args[0][:, 1:].norm(dim=-1)).cpu()

    def _permutation(self, b):
        """(b, 196): new weight of patch j = old weight of patch perm[j]."""
        generator = torch.Generator().manual_seed(self.seed)
        perm = torch.rand(b, config.NUM_PATCHES, generator=generator).argsort(dim=1)
        if self.mode == "permute_keep_high_norm":
            keep = torch.arange(config.NUM_PATCHES).expand(b, -1).clone()
            for i in range(b):
                free = torch.nonzero(~self.high_norm[i]).flatten()
                keep[i, free] = free[torch.randperm(len(free), generator=generator)]
            perm = keep
        return perm

    def _change(self, module, inputs, attn):
        b, heads = attn.shape[:2]
        out = attn.clone()
        if self.mode == "uniform":
            out[:, :, 0, 1:] = attn[:, :, 0, 1:].mean(dim=-1, keepdim=True)
            return out
        keys = self._permutation(b).to(attn.device) + 1  # patch keys are 1..196
        if self.mode == "permute_all_rows":
            index = keys[:, None, None, :].expand(b, heads, attn.shape[2], -1)
            out[..., 1:] = attn.gather(-1, index)
        else:
            out[:, :, 0, 1:] = attn[:, :, 0, :].gather(-1, keys[:, None, :].expand(b, heads, -1))
        return out


@torch.no_grad()
def high_norm_attention(model, x):
    """Per block: number of high-norm tokens entering it, and the share of the [CLS] row's patch
    attention they receive. Two (B, 12) tensors."""
    masks, handles = {}, []
    for i, block in enumerate(model.backbone.blocks):
        handles.append(block.register_forward_pre_hook(
            lambda module, args, i=i: masks.update({i: attribution.register_mask(args[0][:, 1:].norm(dim=-1))})))
    try:
        with AttentionRecorder(model) as recorder:
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    count, share = [], []
    for i in sorted(masks):
        cls = recorder.cls_rows[i][:, :, 1:].mean(dim=1)
        count.append(masks[i].sum(1).float())
        share.append((cls * masks[i]).sum(1) / cls.sum(1))
    return torch.stack(count, 1), torch.stack(share, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--seeds", type=int, default=5, help="shuffles per image")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    model = create_model(pretrained=True, load_head=True, device=device)
    images = load_images(args.split)["images"]
    if args.limit:
        images = images[:args.limit]
    n, n_layers = len(images), len(model.backbone.blocks)
    run = f"pretrained_{args.split}" + (f"_limit{args.limit}" if args.limit else "")

    start_time = time.time()
    clean = np.empty((n, config.NUM_CLASSES), dtype=np.float32)
    logits = {m: np.empty((n_layers, 1 if m == "uniform" else args.seeds, n, config.NUM_CLASSES), dtype=np.float32)
              for m in MODES}
    count, share = torch.empty(n, n_layers), torch.empty(n, n_layers)
    with torch.inference_mode():
        for start in range(0, n, args.batch_size):
            sl = slice(start, min(start + args.batch_size, n))
            x = to_unit(images[sl], device)
            clean[sl] = model(x).float().cpu().numpy()
            c, s = high_norm_attention(model, x)
            count[sl], share[sl] = c.cpu(), s.cpu()
            for layer in range(n_layers):
                for mode in MODES:
                    for seed in range(logits[mode].shape[1]):
                        with AttentionIntervention(model, layer, mode, seed=1000 * seed + start):
                            logits[mode][layer, seed, sl] = model(x).float().cpu().numpy()
    print(f"{run}: {n} images, done after {time.time() - start_time:.0f}s")

    target = clean.argmax(1)
    p_clean = softmax(clean.astype(np.float64))
    rows = []
    for mode in MODES:
        for layer in range(n_layers):
            z = logits[mode][layer].astype(np.float64)  # (seeds, N, C)
            picked = np.take_along_axis(z, np.broadcast_to(target[None, :, None], z.shape[:2] + (1,)), -1)[..., 0]
            per_image = {
                "logit_drop": (clean[np.arange(n), target] - picked).mean(0),
                "abs_logit_change": np.abs(clean[np.arange(n), target] - picked).mean(0),
                "flip_rate": (z.argmax(-1) != target).mean(0),
                "tvd": 0.5 * np.abs(softmax(z) - p_clean).sum(-1).mean(0),
            }
            row = {"mode": mode, "block": layer + 1}
            for metric, values in per_image.items():
                mean, lo, hi = bootstrap_mean_ci(values)
                row.update({metric: mean, f"{metric}_lo": lo, f"{metric}_hi": hi})
            row["high_norm_tokens"] = count[:, layer].mean().item()
            row["cls_attention_on_high_norm"] = share[:, layer].nanmean().item()
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / f"permute_attention_{run}.csv", index=False)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(config.RAW_DIR / f"permute_attention_{run}.npz", clean_logits=clean, target=target,
             **{f"logits_{m}": v for m, v in logits.items()})

    for metric in ("logit_drop", "flip_rate", "tvd"):
        print(f"\n{metric} (mean over images; one block changed at a time)")
        print(table.pivot(index="block", columns="mode", values=metric)[list(MODES)].round(3).to_string())
    print("\nhigh-norm tokens entering each block, and the share of [CLS] patch attention they get")
    print(table[table["mode"] == "permute"].set_index("block")[["high_norm_tokens", "cls_attention_on_high_norm"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
