"""Sanity check E1: how similar are the patch rankings of two models on the same images?
Also reports how much the ranking methods agree with each other inside the first run.

    python -m src.compare_models --a pretrained_val --b random_seed0_val

Following Adebayo et al. (2018), a ranking that barely changes when the weights are randomised
(Spearman rho close to 1) cannot be explaining what the trained model learned.
"""
import argparse

import numpy as np
import pandas as pd

from . import config
from .data import load_images
from .metrics import bootstrap_mean_ci
from .plot_results import AXIS, COLORS, INK_2, LABELS, plt, show_scores  # sets the Agg backend and style


def spearman_rows(a, b):
    """Spearman correlation between matching rows of two (N, 196) score arrays."""
    ra = a.argsort(axis=1).argsort(axis=1).astype(np.float64)
    rb = b.argsort(axis=1).argsort(axis=1).astype(np.float64)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    return (ra * rb).sum(axis=1) / np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))


def methods_in(raw):
    return [key[len("scores_"):] for key in raw if key.startswith("scores_") and "_from_" not in key]


def similarity_figure(table, name):
    d = table.sort_values("mean_rho")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.4), constrained_layout=True)
    y = np.arange(len(d))
    for yi, row in zip(y, d.itertuples()):
        color = COLORS["attention"] if row.method == "attention" else INK_2
        ax.plot([row.lo, row.hi], [yi, yi], color=color, linewidth=2)
        ax.plot(row.mean_rho, yi, "o", color=color, markersize=8, markeredgecolor="#ffffff", markeredgewidth=2)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.set_yticks(y, [LABELS.get(m, m) for m in d.method])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.25, 1)
    ax.set_xlabel("Spearman rank correlation, trained vs. random-init ranking (mean, 95% CI)")
    path = config.FIGURES_DIR / f"rank_similarity_{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def side_by_side_figure(a, b, run_a, run_b, n_rows=4, seed=0):
    """Adebayo-style view: the same pets ranked by the trained and by the random-init model."""
    images = load_images(str(a["split"]))
    classes = images["classes"]
    correct = np.flatnonzero(a["target"] == a["labels"])
    rows = np.sort(np.random.default_rng(seed).choice(correct, size=n_rows, replace=False))
    x = images["images"][rows].float().numpy() / 255
    columns = [("Image", None, None)]
    for method in ("attention", "integrated_gradients"):
        if f"scores_{method}" in a and f"scores_{method}" in b:
            label = LABELS[method]
            columns += [(f"{label}\ntrained", a, method), (f"{label}\nrandom init", b, method)]
    fig, axes = plt.subplots(n_rows, len(columns), figsize=(2.3 * len(columns), 2.5 * n_rows),
                             constrained_layout=True)
    for r, row in enumerate(rows):
        for c, (title, raw, method) in enumerate(columns):
            ax = axes[r, c]
            if raw is None:
                ax.imshow(x[r].transpose(1, 2, 0))
            else:
                show_scores(ax, x[r], raw[f"scores_{method}"][row])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10)
        axes[r, 0].set_ylabel(classes[a["labels"][row]], color=INK_2)
    path = config.FIGURES_DIR / f"side_by_side_{run_a}_vs_{run_b}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default="pretrained_val", help="run with the trained model")
    parser.add_argument("--b", default="random_seed0_val", help="run with the random-init model")
    args = parser.parse_args()

    a = dict(np.load(config.RAW_DIR / f"{args.a}.npz"))
    b = dict(np.load(config.RAW_DIR / f"{args.b}.npz"))
    if not np.array_equal(a["indices"], b["indices"]):
        raise ValueError("the two runs used different images")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for method in [m for m in methods_in(a) if m in methods_in(b)]:
        rho = spearman_rows(a[f"scores_{method}"], b[f"scores_{method}"])
        mean, lo, hi = bootstrap_mean_ci(rho)
        rows.append({"method": method, "mean_rho": mean, "lo": lo, "hi": hi, "median_rho": float(np.median(rho))})
    table = pd.DataFrame(rows)
    name = f"{args.a}_vs_{args.b}"
    table.to_csv(config.RESULTS_DIR / f"rank_similarity_{name}.csv", index=False)
    print("Rank similarity, trained vs. random-init model (Spearman rho per image):")
    print(table.round(3).to_string(index=False))

    methods = methods_in(a)
    agreement = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for m1 in methods:
        for m2 in methods:
            agreement.loc[m1, m2] = spearman_rows(a[f"scores_{m1}"], a[f"scores_{m2}"]).mean()
    agreement.to_csv(config.RESULTS_DIR / f"method_agreement_{args.a}.csv")
    print(f"\nMean Spearman rho between ranking methods ({args.a}):")
    print(agreement.round(2).to_string())

    for path in (similarity_figure(table, name), side_by_side_figure(a, b, args.a, args.b)):
        print(path.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
