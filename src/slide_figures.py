"""Figures for the in-class talk, drawn at the size they appear on the slides (test split).

    python -m src.slide_figures

Writes figures/slides/*.png. Needs results/raw/pretrained_test.npz and
results/raw/top_patches_pretrained_test.npz (from src.run_deletion and src.top_patches).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from torchvision.datasets import OxfordIIITPet

from . import config
from .data import load_images
from .plot_results import AXIS, COLORS, INK, INK_2, LABELS, SEQUENTIAL_BLUE
from .top_patches import MASK_TRANSFORM

OUT = config.FIGURES_DIR / "slides"
RUN = "pretrained_test"
DPI = 250

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 14, "axes.titlesize": 14,
                     "legend.fontsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(path.relative_to(config.ROOT))


def difference_curves(summary):
    """Slide 3: each method's paired difference from random, 0-50% covered."""
    fig, ax = plt.subplots(figsize=(7.6, 4.7), constrained_layout=True)
    d = summary[summary.fraction <= 0.5]
    ax.axhline(0, color=INK_2, linewidth=1.6, linestyle=(0, (4, 2.5)), label="Random (reference)")
    for method in ("integrated_gradients", "grad_x_input", "attention"):
        m = d[d.method == method].sort_values("fraction")
        x = m.fraction * 100
        ax.fill_between(x, m.logit_drop_vs_random_lo, m.logit_drop_vs_random_hi, color=COLORS[method],
                        alpha=0.15, linewidth=0)
        ax.plot(x, m.logit_drop_vs_random, color=COLORS[method], linewidth=2.6, label=LABELS[method])
    att = d[(d.method == "attention") & np.isclose(d.fraction, 0.05)].iloc[0]
    ax.plot(5, att.logit_drop_vs_random, "o", color=COLORS["attention"], markersize=9,
            markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.annotate(f"5% covered: {att.logit_drop_vs_random:+.2f}\n(worse than random)", xy=(5, att.logit_drop_vs_random),
                xytext=(12, -0.5), color=INK, fontsize=12,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 1})
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.65, 2.7)
    ax.set_xlabel("Patches covered (%)")
    ax.set_ylabel("Extra logit drop vs. random")
    ax.legend(loc="upper left", ncol=1)
    save(fig, "difference_vs_random")


def pet_share_bars(top):
    """Slide 4: share of each method's top-10 patches that lies on the pet."""
    rows = top[top.k == 10].set_index("method")
    items = [
        ("attention", "Attention"),
        ("all patches (= random)", "Average patch"),
        ("grad_x_input", "Grad × Input"),
        ("integrated_gradients", "Integrated Grad."),
        ("rollout", "Rollout"),
    ]
    fig, ax = plt.subplots(figsize=(4.4, 2.75), constrained_layout=True)
    y = np.arange(len(items))[::-1]
    for yi, (key, label) in zip(y, items):
        value = rows.loc[key, "pet_share"] * 100
        color = COLORS["attention"] if key == "attention" else ("#b8b8b8" if key.startswith("all") else INK_2)
        ax.barh(yi, value, height=0.66, color=color)
        ax.text(value + 2, yi, f"{value:.0f}%", va="center", color=INK, fontsize=14)
    ax.set_yticks(y, [label for _, label in items], fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 92)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    save(fig, "pet_share")


def crossmodel(summary):
    """Slide 5: sanity check E3."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    for method in ("attention", "attention_from_random_seed0", "random"):
        m = summary[summary.method == method].sort_values("fraction")
        x = m.fraction * 100
        ax.fill_between(x, m.logit_drop_lo, m.logit_drop_hi, color=COLORS[method], alpha=0.15, linewidth=0)
        style = (0, (4, 2.5)) if method == "random" else "-"
        label = {"attention": "Trained model's attention",
                 "attention_from_random_seed0": "Random-init model's attention",
                 "random": "Random patches"}[method]
        ax.plot(x, m.logit_drop, color=COLORS[method], linestyle=style, linewidth=2.6, label=label)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, None)
    ax.set_xlabel("Patches covered (%)")
    ax.set_ylabel("Drop in raw logit")
    ax.legend(loc="upper left")
    save(fig, "crossmodel")


def pick_examples(raw, top_raw, n=3, seed=1):
    """Correctly classified test pets with visible background whose top-10 attention misses the pet."""
    pet = top_raw["pet_share"]
    att = raw["scores_attention"]
    top10 = np.argsort(-att, axis=1)[:, :10]
    top_pet = np.take_along_axis(pet, top10, axis=1).mean(1)
    ok = (raw["target"] == raw["labels"]) & (pet.mean(1) > 0.35) & (pet.mean(1) < 0.6) & (top_pet < 0.1)
    candidates = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    chosen, classes = [], set()
    for i in rng.permutation(candidates):
        if raw["labels"][i] not in classes:
            chosen.append(int(i))
            classes.add(raw["labels"][i])
        if len(chosen) == n:
            break
    return chosen


def full_masks(indices):
    dataset = OxfordIIITPet(config.DATA_DIR, split="test", target_types="segmentation", download=False)
    return [np.asarray(MASK_TRANSFORM(Image.open(dataset._segs[i]))) != 2 for i in indices]


def draw_pet(ax, image, scores, mask=None, boxes=None, tint=False):
    ax.imshow(image.transpose(1, 2, 0))
    if tint:
        rank = scores.argsort().argsort() / (len(scores) - 1)
        layer = np.zeros((config.GRID_SIZE, config.GRID_SIZE, 4))
        layer[..., :3] = plt.matplotlib.colors.to_rgb(SEQUENTIAL_BLUE)
        layer[..., 3] = 0.8 * rank.reshape(config.GRID_SIZE, config.GRID_SIZE) ** 3
        ax.imshow(layer, extent=(-0.5, config.IMAGE_SIZE - 0.5, config.IMAGE_SIZE - 0.5, -0.5),
                  interpolation="nearest")
    if mask is not None:
        ax.contour(mask.astype(float), levels=[0.5], colors="#ffd23f", linewidths=2.2)
    if boxes is not None:
        p = config.PATCH_SIZE
        for b in boxes:
            r, c = divmod(int(b), config.GRID_SIZE)
            ax.add_patch(plt.Rectangle((c * p - 0.5, r * p - 0.5), p, p, fill=True, facecolor=COLORS["attention"],
                                       alpha=0.45, edgecolor="white", linewidth=1.4))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def examples(raw, top_raw):
    indices = pick_examples(raw, top_raw)
    images = load_images("test")["images"][indices].float().numpy() / 255
    masks = full_masks(raw["indices"][indices].tolist())
    scores = raw["scores_attention"][indices]

    fig = plt.figure(figsize=(4.2, 4.2))
    ax = fig.add_axes((0, 0, 1, 1))  # no margin: the photo fills the picture
    draw_pet(ax, images[0], scores[0], tint=True)
    save(fig, "hero_attention")

    fig, axes = plt.subplots(1, len(indices), figsize=(7.8, 2.75), constrained_layout=True)
    for ax, image, s, mask in zip(axes, images, scores, masks):
        draw_pet(ax, image, s, mask=mask, boxes=np.argsort(-s)[:10])
    save(fig, "register_examples")
    print("example rows:", indices)


def main():
    summary = pd.read_csv(config.RESULTS_DIR / f"deletion_{RUN}.csv")
    top = pd.read_csv(config.RESULTS_DIR / f"top_patches_{RUN}.csv")
    raw = dict(np.load(config.RAW_DIR / f"{RUN}.npz"))
    top_raw = dict(np.load(config.RAW_DIR / f"top_patches_{RUN}.npz"))
    difference_curves(summary)
    pet_share_bars(top)
    crossmodel(summary)
    examples(raw, top_raw)


if __name__ == "__main__":
    main()
