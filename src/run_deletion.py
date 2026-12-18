"""Cover the top-ranked patches and record how the model's logits change (deletion curves).

    python -m src.run_deletion --split val
    python -m src.run_deletion --split val --random --seed 0
    python -m src.run_deletion --split val --methods attention --limit 64   # quick test
    python -m src.run_deletion --split val --summary-only   # redo the CSVs from the saved logits

Follow-up runs on the same images (the random orders are the same as in the main run):

    # register removal: attention with the high-norm tokens covered last, and the norm ranking itself
    python -m src.run_deletion --split test --methods attention,attention_noreg,norm --name pretrained_test_registers \
        --scores-from pretrained_test:integrated_gradients,pretrained_test:grad_x_input
    # attention of every block (attention_l11 is the last block, the same as attention)
    python -m src.run_deletion --split test --name pretrained_test_layers \
        --methods attention_l0,attention_l1,...,attention_l11

Outputs are named <model>_<split>, e.g. pretrained_val. A run with --limit or a non-default --methods
gets a suffix (pretrained_val_limit64_attention), so a quick test never overwrites a full run.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from . import attribution, config
from .data import load_images, mean_color, to_unit
from .masking import cover_patches, patch_counts
from .metrics import bootstrap_mean_ci, curve_area, output_changes
from .models import create_model, model_tag

METHODS = ("attention", "rollout", "gradient", "grad_x_input", "integrated_gradients")
FRACTIONS = [round(0.05 * i, 2) for i in range(21)]
AREA_METRICS = ("logit_drop", "margin_drop", "prob_drop", "flip_rate")
PAIRED_METRICS = ("logit_drop", "margin_drop")  # per-fraction differences from random


def batches(n, size):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


@torch.no_grad()
def clean_logits(model, images, device, batch_size):
    return torch.cat([model(to_unit(images[sl], device)).float().cpu() for sl in batches(len(images), batch_size)])


def score_batch(method, model, x, target, fill, ig_steps):
    if method == "attention":
        return attribution.attention_scores(model, x)
    if method.startswith("attention_l"):  # attention_l5 = block 5, counting from 0
        return attribution.attention_scores(model, x, layer=int(method[len("attention_l"):]))
    if method == "attention_noreg":
        return attribution.attention_without_registers(model, x)
    if method == "norm":  # covers the high-norm tokens first
        return attribution.token_norm_scores(model, x)
    if method == "occlusion":
        return attribution.occlusion_scores(model, x, target, fill)
    if method == "rollout":
        return attribution.rollout_scores(model, x)
    if method == "gradient":
        return attribution.gradient_scores(model, x, target)
    if method == "grad_x_input":
        return attribution.grad_x_input_scores(model, x, target, fill)
    if method == "integrated_gradients":
        return attribution.integrated_gradients_scores(model, x, target, fill, ig_steps)
    raise ValueError(f"unknown method {method!r}")


def compute_scores(model, images, target, fill, methods, device, batch_size, ig_steps):
    """Patch scores (N, 196) for every method, computed once on the clean images."""
    scores = {m: torch.empty(len(images), config.NUM_PATCHES) for m in methods}
    for sl in batches(len(images), batch_size):
        x = to_unit(images[sl], device)
        t = target[sl].to(device)
        for m in methods:
            scores[m][sl] = score_batch(m, model, x, t, fill, ig_steps).float().cpu()
    return scores


def load_scores_from_runs(specs, indices):
    """Scores saved by earlier runs on the same images, e.g. "random_seed0_val:attention" gives the
    random model's attention ranking (cross-model test E3). Named "<method>_from_<model>"."""
    extra = {}
    for spec in specs:
        other_run, method = spec.split(":")
        raw = np.load(config.RAW_DIR / f"{other_run}.npz")
        # a --limit run uses the first images of the split, so it can borrow the first rows
        if not np.array_equal(raw["indices"][:len(indices)], indices):
            raise ValueError(f"{other_run} was run on different images")
        extra[f"{method}_from_{raw['model']}"] = torch.from_numpy(raw[f"scores_{method}"][:len(indices)])
    return extra


def build_orders(scores, n, random_seeds):
    """Covering order of every condition: each row lists patch indices, first covered first."""
    orders = {m: s.argsort(dim=1, descending=True) for m, s in scores.items()}
    if "attention" in scores:
        orders["attention_low"] = scores["attention"].argsort(dim=1)  # least-attended first
    for seed in range(random_seeds):
        orders[f"random_{seed}"] = attribution.random_scores(n, seed).argsort(dim=1)
    return orders


@torch.inference_mode()
def masked_logits(model, images, orders, counts, fill, device, batch_size):
    """Logits after covering the first k patches of each order: (conditions, fractions, N, 37)."""
    names = list(orders)
    out = np.empty((len(names), len(counts), len(images), config.NUM_CLASSES), dtype=np.float32)
    for sl in batches(len(images), batch_size):
        x = to_unit(images[sl], device)
        for ci, name in enumerate(names):
            order = orders[name][sl].to(device)
            for fi, k in enumerate(counts):
                out[ci, fi, sl] = model(cover_patches(x, order, k, fill)).float().cpu().numpy()
    return names, out


def summarize(names, logits, clean, target, labels, fractions):
    """Mean and 95% bootstrap interval per method and fraction, plus each method's paired difference
    from random on the same images (columns containing `vs_random`; for the areas also a Wilcoxon
    signed-rank p-value). The random repeats are averaged per image first, so "random" counts each
    image once."""
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault("random" if name.startswith("random_") else name, []).append(i)
    curves = {}
    for method, idx in groups.items():
        changes = output_changes(clean, logits[idx], target, labels)
        curves[method] = {metric: values.mean(axis=0) for metric, values in changes.items()}  # (F, N)
    reference = curves.get("random")
    rows, areas = [], []
    for method, changes in curves.items():
        for fi, fraction in enumerate(fractions):
            row = {"method": method, "fraction": fraction}
            for metric, values in changes.items():
                mean, lo, hi = bootstrap_mean_ci(values[fi])
                row.update({metric: mean, f"{metric}_lo": lo, f"{metric}_hi": hi})
                if reference is not None and metric in PAIRED_METRICS:
                    mean, lo, hi = bootstrap_mean_ci(values[fi] - reference[metric][fi])
                    row.update({f"{metric}_vs_random": mean, f"{metric}_vs_random_lo": lo,
                                f"{metric}_vs_random_hi": hi})
            rows.append(row)
        for metric in AREA_METRICS:
            area = curve_area(changes[metric], fractions)
            mean, lo, hi = bootstrap_mean_ci(area)
            entry = {"method": method, "metric": metric, "area": mean, "lo": lo, "hi": hi}
            if reference is not None:
                diff = area - curve_area(reference[metric], fractions)
                mean, lo, hi = bootstrap_mean_ci(diff)
                # scipy raises when every difference is zero; there is nothing to test then
                p = wilcoxon(diff).pvalue if method != "random" and np.any(diff != 0) else np.nan
                entry.update({"vs_random": mean, "vs_random_lo": lo, "vs_random_hi": hi, "vs_random_p": p})
            areas.append(entry)
    return pd.DataFrame(rows), pd.DataFrame(areas)


def write_summary(run, names, logits, clean, target, labels, fractions):
    """Write results/deletion_<run>.csv and results/deletion_area_<run>.csv and print the headline numbers."""
    summary, areas = summarize(names, logits, clean, target, labels, fractions)
    summary.to_csv(config.RESULTS_DIR / f"deletion_{run}.csv", index=False)
    areas.to_csv(config.RESULTS_DIR / f"deletion_area_{run}.csv", index=False)

    table = summary[summary.fraction.isin([0.1, 0.25, 0.5])].pivot(index="method", columns="fraction", values="logit_drop")
    print("\nMean drop in the raw logit of the originally predicted class:")
    print(table.round(3).to_string())
    columns = ["area", "lo", "hi"] + (["vs_random", "vs_random_lo", "vs_random_hi"] if "vs_random" in areas else [])
    print("\nArea under the logit-drop curve (its average height over 0-100% covered), with 95% CI,")
    print("and its paired difference from random on the same images:")
    print(areas[areas.metric == "logit_drop"].set_index("method")[columns].round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--random", action="store_true", help="use the randomly initialised encoder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated ranking methods")
    parser.add_argument("--random-seeds", type=int, default=5, help="number of random-order repeats")
    parser.add_argument("--ig-steps", type=int, default=config.IG_STEPS)
    parser.add_argument("--batch-size", type=int, default=256, help="batch size for forward passes")
    parser.add_argument("--grad-batch-size", type=int, default=64, help="batch size for scoring")
    parser.add_argument("--scores-from", default="",
                        help="comma-separated RUN:METHOD rankings saved by earlier runs, "
                             "e.g. random_seed0_val:attention")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N images")
    parser.add_argument("--name", default=None, help="output name (default: <model>_<split>)")
    parser.add_argument("--summary-only", action="store_true",
                        help="recompute the CSV summaries from results/raw/<run>.npz without running the model")
    args = parser.parse_args()

    pretrained = not args.random
    tag = model_tag(pretrained, args.seed)
    methods = [m for m in args.methods.split(",") if m]
    run = args.name or "_".join(
        [tag, args.split]
        + ([f"limit{args.limit}"] if args.limit else [])
        + (["-".join(methods)] if methods != list(METHODS) else [])
    )
    if args.summary_only:
        raw = np.load(config.RAW_DIR / f"{run}.npz")
        write_summary(run, [str(c) for c in raw["conditions"]], raw["masked_logits"], raw["clean_logits"],
                      raw["target"], raw["labels"], raw["fractions"].tolist())
        return

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True  # rankings match full float32 (Spearman > 0.999)
    torch.backends.cudnn.allow_tf32 = True

    data = load_images(args.split)
    images, labels = data["images"], data["labels"]
    if args.limit:
        images, labels = images[:args.limit], labels[:args.limit]
    fill = mean_color().view(1, 3, 1, 1).to(device)
    model = create_model(pretrained=pretrained, seed=args.seed, load_head=True, device=device)

    start = time.time()
    clean = clean_logits(model, images, device, args.batch_size)
    target = clean.argmax(1)
    print(f"{run}: {len(images)} images, clean accuracy {(target == labels).float().mean():.4f}")
    scores = compute_scores(model, images, target, fill, methods, device, args.grad_batch_size, args.ig_steps)
    indices = data["indices"][:len(images)].numpy()
    scores.update(load_scores_from_runs([s for s in args.scores_from.split(",") if s], indices))
    print(f"scores done after {time.time() - start:.0f}s")
    orders = build_orders(scores, len(images), args.random_seeds)
    names, logits = masked_logits(model, images, orders, patch_counts(FRACTIONS), fill, device, args.batch_size)
    print(f"covering done after {time.time() - start:.0f}s")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        config.RAW_DIR / f"{run}.npz",
        model=np.array(tag),
        split=np.array(args.split),
        conditions=np.array(names),
        fractions=np.array(FRACTIONS),
        clean_logits=clean.numpy(),
        target=target.numpy(),
        labels=labels.numpy(),
        indices=indices,
        masked_logits=logits,
        **{f"scores_{m}": s.numpy() for m, s in scores.items()},
    )
    write_summary(run, names, logits, clean.numpy(), target.numpy(), labels.numpy(), FRACTIONS)


if __name__ == "__main__":
    main()
