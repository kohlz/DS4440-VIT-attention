"""Figures and a markdown table from the outputs of `src.run_deletion`.

    python -m src.plot_results --run pretrained_val

Colours come from the validated default palette of the dataviz guidelines. No panel shows more
than four coloured series (all six methods together would fail the colour-blind checks), random
is a dashed neutral grey reference (the dash keeps it apart from the red line of sanity check E3
under protanopia), and every figure has a table twin in results/.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from . import attribution, config  # noqa: E402
from .data import load_images, mean_color  # noqa: E402
from .masking import cover_patches  # noqa: E402

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL_BLUE = "#1b64be"
COLORS = {
    "attention": "#257de0",
    "attention_low": "#f47230",
    "rollout": "#00b894",
    "gradient": "#f2a600",
    "grad_x_input": "#ee7fac",
    "integrated_gradients": "#008a17",
    "attention_from_random_seed0": "#ec4647",
    "random": "#7a7a7a",
}
LABELS = {
    "attention_from_random_seed0": "Attention of the random-init model",
    "attention": "Attention (last layer)",
    "attention_low": "Lowest attention first",
    "rollout": "Attention rollout",
    "gradient": "Vanilla gradient",
    "grad_x_input": "Gradient × (input − mean)",
    "integrated_gradients": "Integrated Gradients",
    "random": "Random",
}
METRICS = {
    "logit_drop": "Drop in raw logit",
    "margin_drop": "Drop in logit margin",
    "accuracy": "Accuracy (%)",
}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 200,
})


def draw_curves(ax, summary, methods, metric):
    """Mean curve per method with its 95% bootstrap band (a 12% wash of the line colour)."""
    scale = 100 if metric == "accuracy" else 1
    for method in methods:
        d = summary[summary.method == method].sort_values("fraction")
        x = d.fraction * 100
        color = COLORS.get(method, INK_2)
        ax.fill_between(x, d[f"{metric}_lo"] * scale, d[f"{metric}_hi"] * scale, color=color, alpha=0.12, linewidth=0)
        linestyle = (0, (4, 2.5)) if method == "random" else "-"
        ax.plot(x, d[metric] * scale, color=color, linestyle=linestyle, label=LABELS.get(method, method))
    if metric != "accuracy":
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Patches covered (%)")


def metrics_figure(summary, run):
    """Attention vs. its two controls, under three metrics side by side."""
    methods = ["attention", "attention_low", "random"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        draw_curves(ax, summary, methods, metric)
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(methods))
    path = config.FIGURES_DIR / f"metrics_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def methods_figure(summary, run):
    """Drop in raw logit for every ranking method, split into attention-based and gradient-based."""
    available = set(summary.method)
    panels = [
        ("Attention-based rankings", ["attention", "rollout", "attention_low", "random"]),
        ("Gradient-based rankings", ["integrated_gradients", "grad_x_input", "gradient", "attention", "random"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, constrained_layout=True)
    for ax, (title, methods) in zip(axes, panels):
        draw_curves(ax, summary, [m for m in methods if m in available], "logit_drop")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    axes[0].set_ylabel("Drop in raw logit of the predicted class")
    path = config.FIGURES_DIR / f"methods_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def crossmodel_figure(summary, run):
    """Sanity check E3: covering the patches a randomly initialised model attends to."""
    methods = ["attention", "attention_from_random_seed0", "random"]
    fig, ax = plt.subplots(figsize=(6, 4.4), constrained_layout=True)
    draw_curves(ax, summary, [m for m in methods if m in set(summary.method)], "logit_drop")
    ax.set_title("Whose attention picks the patches?")
    ax.set_ylabel("Drop in raw logit of the predicted class")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    path = config.FIGURES_DIR / f"crossmodel_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def area_figure(areas, run):
    """Area under the logit-drop curve with 95% intervals. Attention is highlighted in blue."""
    d = areas[areas.metric == "logit_drop"].sort_values("area")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.2), constrained_layout=True)
    y = np.arange(len(d))
    for yi, row in zip(y, d.itertuples()):
        color = COLORS["attention"] if row.method == "attention" else INK_2
        ax.plot([row.lo, row.hi], [yi, yi], color=color, linewidth=2)
        ax.plot(row.area, yi, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_yticks(y, [LABELS.get(m, m) for m in d.method])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average drop in raw logit over 0–100% covered (higher = more faithful)")
    path = config.FIGURES_DIR / f"area_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def show_scores(ax, image, scores):
    """Greyscale photo with patches tinted by rank: the darker the blue, the earlier it is covered."""
    ax.imshow(image.mean(0), cmap="gray", vmin=0, vmax=1)
    rank = scores.argsort().argsort() / (len(scores) - 1)
    tint = np.zeros((config.GRID_SIZE, config.GRID_SIZE, 4))
    tint[..., :3] = matplotlib.colors.to_rgb(SEQUENTIAL_BLUE)
    tint[..., 3] = 0.85 * rank.reshape(config.GRID_SIZE, config.GRID_SIZE) ** 2
    ax.imshow(tint, extent=(-0.5, config.IMAGE_SIZE - 0.5, config.IMAGE_SIZE - 0.5, -0.5), interpolation="nearest")


def examples_figure(raw, split, run, n_rows=4, fraction=0.25, seed=0):
    """A few correctly classified validation pets: what each method ranks highly, and what the
    covered images look like."""
    images = load_images(split)
    classes = images["classes"]
    correct = np.flatnonzero(raw["target"] == raw["labels"])
    rows = np.sort(np.random.default_rng(seed).choice(correct, size=n_rows, replace=False))
    k = int(round(fraction * config.NUM_PATCHES))
    fill = mean_color().view(1, 3, 1, 1)
    x = images["images"][rows].float() / 255
    attention = torch.from_numpy(raw["scores_attention"][rows])
    random_order = attribution.random_scores(len(raw["target"]), 0).argsort(dim=1)[rows]
    covered_attention = cover_patches(x, attention.argsort(dim=1, descending=True), k, fill)
    covered_random = cover_patches(x, random_order, k, fill)

    columns = [("Image", None), ("Attention (last layer)", "scores_attention")]
    if "scores_integrated_gradients" in raw:
        columns.append(("Integrated Gradients", "scores_integrated_gradients"))
    columns += [(f"Top {fraction:.0%} by attention covered", "covered_attention"),
                (f"Random {fraction:.0%} covered", "covered_random")]
    fig, axes = plt.subplots(n_rows, len(columns), figsize=(2.3 * len(columns), 2.4 * n_rows), constrained_layout=True)
    for r, row in enumerate(rows):
        for c, (title, key) in enumerate(columns):
            ax = axes[r, c]
            if key is None:
                ax.imshow(x[r].permute(1, 2, 0).numpy())
            elif key == "covered_attention":
                ax.imshow(covered_attention[r].permute(1, 2, 0).numpy())
            elif key == "covered_random":
                ax.imshow(covered_random[r].permute(1, 2, 0).numpy())
            else:
                show_scores(ax, x[r].numpy(), raw[key][row])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10)
        axes[r, 0].set_ylabel(classes[raw["labels"][row]], color=INK_2)
    path = config.FIGURES_DIR / f"examples_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def markdown_table(summary, areas, run):
    """The table twin of the figures: values at 10/25/50% covered plus the curve areas."""
    lines = [f"# Deletion results: {run}", ""]
    for metric, title in METRICS.items():
        scale = 100 if metric == "accuracy" else 1
        lines += [f"## {title} (95% CI)", "", "| Method | 10% | 25% | 50% |", "|---|---|---|---|"]
        for method in summary.method.unique():
            cells = []
            for fraction in (0.1, 0.25, 0.5):
                row = summary[(summary.method == method) & np.isclose(summary.fraction, fraction)].iloc[0]
                cells.append(f"{row[metric] * scale:.2f} [{row[metric + '_lo'] * scale:.2f}, {row[metric + '_hi'] * scale:.2f}]")
            lines.append(f"| {LABELS.get(method, method)} | " + " | ".join(cells) + " |")
        lines.append("")
    paired = "vs_random" in areas
    lines += ["## Area under the curve (average over 0–100% covered, 95% CI)", "",
              "| Method | Logit drop | Margin drop | Flip rate |" + (" Logit drop minus random, paired |" if paired else ""),
              "|---|---|---|---|" + ("---|" if paired else "")]
    for method in areas.method.unique():
        cells = []
        for metric in ("logit_drop", "margin_drop", "flip_rate"):
            row = areas[(areas.method == method) & (areas.metric == metric)].iloc[0]
            cells.append(f"{row.area:.3f} [{row.lo:.3f}, {row.hi:.3f}]")
        if paired:
            row = areas[(areas.method == method) & (areas.metric == "logit_drop")].iloc[0]
            cells.append(f"{row.vs_random:+.3f} [{row.vs_random_lo:+.3f}, {row.vs_random_hi:+.3f}]")
        lines.append(f"| {LABELS.get(method, method)} | " + " | ".join(cells) + " |")
    path = config.RESULTS_DIR / f"table_{run}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="pretrained_val", help="name used by run_deletion, e.g. pretrained_val")
    args = parser.parse_args()

    summary = pd.read_csv(config.RESULTS_DIR / f"deletion_{args.run}.csv")
    areas = pd.read_csv(config.RESULTS_DIR / f"deletion_area_{args.run}.csv")
    raw = dict(np.load(config.RAW_DIR / f"{args.run}.npz"))
    split = str(raw["split"])
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = [metrics_figure(summary, args.run), methods_figure(summary, args.run), area_figure(areas, args.run)]
    if "attention_from_random_seed0" in set(summary.method):
        paths.append(crossmodel_figure(summary, args.run))
    if "scores_attention" in raw:
        paths.append(examples_figure(raw, split, args.run))
    paths.append(markdown_table(summary, areas, args.run))
    for path in paths:
        print(path.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
