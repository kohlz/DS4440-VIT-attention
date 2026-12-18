"""Figures and a markdown table for the two follow-up tests, run after the main deletion runs:

1. Register removal (run <model>_<split>_registers): attention with the high-norm tokens covered
   last, the norm ranking itself, and the gradient rankings of the main run for comparison.
2. Attention of every block (run <model>_<split>_layers).
3. Occlusion, a ranking without gradients (run <model>_<split>_occlusion), if it exists.
4. Changing one block's attention while the model runs (src.permute_attention), if it exists.

    python -m src.run_deletion ...          # see the docstring of src.run_deletion
    python -m src.top_patches --run pretrained_test_layers
    python -m src.registers --run pretrained_test
    python -m src.permute_attention --split test
    python -m src.plot_followups --split test

Same style and colours as src.plot_results; the attention ranking without high-norm tokens gets
the palette's violet, and the norm and occlusion rankings (never in the same figure) the primary
ink. Each line is labelled directly.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .plot_results import AXIS, COLORS, INK, INK_2, LABELS

COLORS = {**COLORS, "attention_noreg": "#6a4ce2", "norm": INK, "occlusion": INK,
          "integrated_gradients_from_pretrained": COLORS["integrated_gradients"],
          "grad_x_input_from_pretrained": COLORS["grad_x_input"],
          "gradient_from_pretrained": COLORS["gradient"]}
LABELS = {**LABELS, "attention_noreg": "Attention, high-norm tokens last",
          "norm": "Token norm",
          "occlusion": "Occlusion (one patch at a time)",
          "integrated_gradients_from_pretrained": "Integrated Gradients",
          "grad_x_input_from_pretrained": "Gradient × (input − mean)",
          "gradient_from_pretrained": "Vanilla gradient"}
REGISTER_METHODS = ["attention", "attention_noreg", "integrated_gradients_from_pretrained", "norm"]
OCCLUSION_METHODS = ["attention", "occlusion", "integrated_gradients_from_pretrained", "grad_x_input_from_pretrained"]
SMALL_FRACTIONS = (0.05, 0.1, 0.15, 0.25)
PERMUTE_COLORS = {"permute": COLORS["attention"], "permute_keep_high_norm": "#6a4ce2",
                  "uniform": COLORS["gradient"], "permute_all_rows": INK}
PERMUTE_LABELS = {"permute": "[CLS] row shuffled",
                  "permute_keep_high_norm": "[CLS] row shuffled, high-norm tokens kept",
                  "uniform": "[CLS] row made uniform",
                  "permute_all_rows": "Every row shuffled"}


def at(summary, method, fraction):
    return summary[(summary.method == method) & np.isclose(summary.fraction, fraction)].iloc[0]


def difference_figure(summary, run, methods, title, name, max_fraction=0.5):
    """Paired difference from random over the first half of the curve."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.axhline(0, color=INK_2, linewidth=1, linestyle=(0, (4, 2.5)), zorder=1)
    ax.text(max_fraction * 100, 0, " Random", color=INK_2, va="center", fontsize=9)
    ends = []
    for method in methods:
        d = summary[(summary.method == method) & (summary.fraction <= max_fraction + 1e-9)].sort_values("fraction")
        x, color = d.fraction * 100, COLORS[method]
        ax.fill_between(x, d.logit_drop_vs_random_lo, d.logit_drop_vs_random_hi, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, d.logit_drop_vs_random, color=color)
        ends.append([d.logit_drop_vs_random.iloc[-1], method])
    # direct labels at the right end, nudged apart so they do not overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.17)
    for y, method in ends:
        ax.text(max_fraction * 100 + 0.8, y, LABELS[method], color=INK, va="center", fontsize=9)
    ax.set_xlim(0, max_fraction * 100)
    ax.set_xlabel("Patches covered (%)")
    ax.set_ylabel("Logit drop minus random's, same images")
    ax.set_title(title)
    path = config.FIGURES_DIR / f"{name}_{run}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def difference_table(summary, areas, methods):
    lines = ["| Ranking | " + " | ".join(f"{f:.0%}" for f in SMALL_FRACTIONS) + " | Whole curve |",
             "|---|" + "---|" * (len(SMALL_FRACTIONS) + 1)]
    for method in methods:
        cells = [fmt(*at(summary, method, f)[["logit_drop_vs_random", "logit_drop_vs_random_lo",
                                               "logit_drop_vs_random_hi"]]) for f in SMALL_FRACTIONS]
        area = areas[(areas.method == method) & (areas.metric == "logit_drop")].iloc[0]
        cells.append(fmt(area.vs_random, area.vs_random_lo, area.vs_random_hi))
        lines.append(f"| {LABELS.get(method, method)} | " + " | ".join(cells) + " |")
    return lines + [""]


def permute_figure(table, run):
    """Output change when one block's attention is changed, per block and intervention."""
    panels = [("Drop in the predicted class's logit", "logit_drop", 1),
              ("Prediction changed (%)", "flip_rate", 100)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for ax, (title, metric, scale) in zip(axes, panels):
        for mode, color in PERMUTE_COLORS.items():
            d = table[table["mode"] == mode].sort_values("block")
            ax.fill_between(d.block, d[f"{metric}_lo"] * scale, d[f"{metric}_hi"] * scale,
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(d.block, d[metric] * scale, color=color, marker="o", markersize=5,
                    markeredgecolor="#ffffff", markeredgewidth=1.2, label=PERMUTE_LABELS[mode])
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Block whose attention is changed (1 = first, 12 = last)")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    path = config.FIGURES_DIR / f"permute_attention_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def layer_table(summary, areas, top):
    rows = []
    for layer in range(12):
        method = f"attention_l{layer}"
        area = areas[(areas.method == method) & (areas.metric == "logit_drop")].iloc[0]
        five = at(summary, method, 0.05)
        pet = top[(top.method == method) & (top.k == 10)].iloc[0]
        rows.append({"block": layer + 1,
                     "area_vs_random": area.vs_random, "area_lo": area.vs_random_lo, "area_hi": area.vs_random_hi,
                     "at5_vs_random": five.logit_drop_vs_random, "at5_lo": five.logit_drop_vs_random_lo,
                     "at5_hi": five.logit_drop_vs_random_hi,
                     "pet_share_top10": pet.pet_share, "pet_lo": pet.pet_lo, "pet_hi": pet.pet_hi})
    return pd.DataFrame(rows)


def layers_figure(table, pet_all, run):
    """Three panels over the 12 blocks: whole-curve area, the 5% point, and where the top 10 lie."""
    panels = [
        ("Whole curve: logit drop minus random", "area_vs_random", "area_lo", "area_hi", 0),
        ("Top 5% covered: logit drop minus random", "at5_vs_random", "at5_lo", "at5_hi", 0),
        ("Top-10 patches on the pet (%)", "pet_share_top10", "pet_lo", "pet_hi", pet_all),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    color = COLORS["attention"]
    for ax, (title, col, lo, hi, reference) in zip(axes, panels):
        scale = 100 if col == "pet_share_top10" else 1
        ax.axhline(reference * scale, color=INK_2, linewidth=1, linestyle=(0, (4, 2.5)), zorder=1)
        ax.plot(table.block, table[col] * scale, color=color, zorder=2)
        ax.errorbar(table.block, table[col] * scale,
                    yerr=[(table[col] - table[lo]) * scale, (table[hi] - table[col]) * scale],
                    fmt="o", color=color, markersize=6, markeredgecolor="#ffffff", markeredgewidth=1.5,
                    elinewidth=1.5, capsize=0, zorder=3)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Block (1 = first, 12 = last)")
        ax.set_title(title)
    axes[0].text(12.4, 0, "random", color=INK_2, fontsize=9, va="bottom", ha="right")
    axes[1].text(12.4, 0, "random", color=INK_2, fontsize=9, va="bottom", ha="right")
    axes[2].text(8.5, pet_all * 100 - 1, "all patches", color=INK_2, fontsize=9, va="top", ha="center")
    path = config.FIGURES_DIR / f"layers_{run}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fmt(mean, lo, hi, scale=1, sign=True):
    f = "+.2f" if sign else ".2f"
    return f"{mean * scale:{f}} [{lo * scale:{f}}, {hi * scale:{f}}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    args = parser.parse_args()
    split = args.split
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# Follow-up tests: pretrained_{split}", ""]
    paths = []

    run = f"pretrained_{split}_registers"
    summary = pd.read_csv(config.RESULTS_DIR / f"deletion_{run}.csv")
    areas = pd.read_csv(config.RESULTS_DIR / f"deletion_area_{run}.csv")
    paths.append(difference_figure(summary, run, REGISTER_METHODS, "Covering the high-norm tokens last", "registers"))
    lines += ["## Register removal: logit drop minus random's (paired, 95% CI)", ""]
    lines += difference_table(summary, areas, ["attention", "attention_noreg", "norm", "integrated_gradients_from_pretrained",
                                               "grad_x_input_from_pretrained", "attention_low"])

    registers_csv = config.RESULTS_DIR / f"registers_pretrained_{split}.csv"
    if registers_csv.exists():
        reg = pd.read_csv(registers_csv)
        lines += ["## High-norm tokens before and after covering the top k patches (mean, 95% CI)", "",
                  "| Ranking | k | Before | After | Covered | Covered ones still high-norm | "
                  "New positions among those after | Attention on them after |", "|---|---|---|---|---|---|---|---|"]
        for r in reg.itertuples():
            cells = [fmt(getattr(r, s), getattr(r, s + "_lo"), getattr(r, s + "_hi"), sign=False)
                     for s in ("registers_before", "registers_after", "covered_registers")]
            cells += [fmt(getattr(r, s), getattr(r, s + "_lo"), getattr(r, s + "_hi"), scale=100, sign=False) + "%"
                      for s in ("covered_still_register", "new_register_share", "attention_on_registers_after")]
            lines.append(f"| {r.ranking} | {r.k} | " + " | ".join(cells) + " |")
        lines.append("")

    run = f"pretrained_{split}_layers"
    summary = pd.read_csv(config.RESULTS_DIR / f"deletion_{run}.csv")
    areas = pd.read_csv(config.RESULTS_DIR / f"deletion_area_{run}.csv")
    top = pd.read_csv(config.RESULTS_DIR / f"top_patches_{run}.csv")
    table = layer_table(summary, areas, top)
    pet_all = top[(top.method == "all patches (= random)") & (top.k == 10)].pet_share.iloc[0]
    paths.append(layers_figure(table, pet_all, run))
    lines += ["## Attention of each block (95% CI)", "",
              "| Block | Whole curve minus random | Top 5% minus random | Top-10 on the pet |", "|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.block} | {fmt(r.area_vs_random, r.area_lo, r.area_hi)} | "
                     f"{fmt(r.at5_vs_random, r.at5_lo, r.at5_hi)} | "
                     f"{fmt(r.pet_share_top10, r.pet_lo, r.pet_hi, scale=100, sign=False)}% |")
    lines += ["", f"All patches: {pet_all:.0%} on the pet.", ""]

    run = f"pretrained_{split}_occlusion"
    if (config.RESULTS_DIR / f"deletion_{run}.csv").exists():
        summary = pd.read_csv(config.RESULTS_DIR / f"deletion_{run}.csv")
        areas = pd.read_csv(config.RESULTS_DIR / f"deletion_area_{run}.csv")
        paths.append(difference_figure(summary, run, OCCLUSION_METHODS, "A ranking without gradients: occlusion",
                                       "occlusion"))
        lines += ["## Occlusion, a ranking without gradients: logit drop minus random's (paired, 95% CI)", ""]
        lines += difference_table(summary, areas, ["attention", "occlusion", "integrated_gradients_from_pretrained",
                                                   "grad_x_input_from_pretrained", "gradient_from_pretrained"])

    permute_csv = config.RESULTS_DIR / f"permute_attention_pretrained_{split}.csv"
    if permute_csv.exists():
        table = pd.read_csv(permute_csv)
        paths.append(permute_figure(table, f"pretrained_{split}"))
        lines += ["## Changing one block's attention while the model runs (mean over images, 95% CI)", "",
                  "Drop in the predicted class's logit / prediction changed:", "",
                  "| Block | " + " | ".join(PERMUTE_LABELS.values()) + " |", "|---|" + "---|" * len(PERMUTE_LABELS)]
        for block in range(1, 13):
            cells = []
            for mode in PERMUTE_LABELS:
                r = table[(table["mode"] == mode) & (table.block == block)].iloc[0]
                cells.append(f"{fmt(r.logit_drop, r.logit_drop_lo, r.logit_drop_hi)} / {r.flip_rate:.1%}")
            lines.append(f"| {block} | " + " | ".join(cells) + " |")
        lines += ["", "High-norm tokens entering each block and the share of [CLS] patch attention they get:", "",
                  "| Block | High-norm tokens | Their share of [CLS] attention |", "|---|---|---|"]
        for r in table[table["mode"] == "permute"].sort_values("block").itertuples():
            lines.append(f"| {r.block} | {r.high_norm_tokens:.2f} | {r.cls_attention_on_high_norm:.1%} |")
        lines.append("")

    path = config.RESULTS_DIR / f"table_followups_{split}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    for p in paths + [path]:
        print(p.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
