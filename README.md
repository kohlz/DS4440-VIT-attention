# Testing Attention in a Vision Transformer

DS4440 course project. Do the image patches that a Vision Transformer attends to most actually drive its predictions?

The project stress-tests last-layer [CLS] attention in DeiT-Small on the Oxford-IIIT Pet dataset (37 breeds). Each method ranks the 196 image patches, the top-ranked patches are covered with the training-set mean color, and we measure how much the model's output changes. A ranking that reflects what the model relies on should hurt the prediction the most.

## Research questions

1. **Faithfulness.** Does covering high-attention patches lower the raw logit of the originally predicted class more than covering low-attention or random patches?
2. **Attention vs. gradients.** How does attention compare with gradient-based attribution (Vanilla Gradient, Gradient × Input, Integrated Gradients)?
3. **Sanity check.** Following Adebayo et al. (2018), do the attention maps and the masking effect depend on learned weights? The experiments are repeated on a randomly initialized DeiT-Small.

## Setup

- Model: `deit_small_patch16_224` from timm, ImageNet-pretrained. The encoder stays frozen and a linear head (384 → 37) is trained.
- Data: Oxford-IIIT Pet. A stratified validation split is taken from the official trainval split; the official test split is used for final results.
- Metrics: drop in the raw logit of the originally predicted class (primary), drop in the logit margin, accuracy drop and prediction flip rate, drop in softmax probability, and the area under the deletion curve (0–100% of patches covered).

## Environment

Python 3.11 with a CUDA 12.8 build of PyTorch, which RTX 50-series GPUs need:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## How to run

Run every command from the repository root.

```
python -m src.data                  # download Oxford-IIIT Pet (~800 MB), fix the split, cache images
python -m src.train_probe           # train the linear head on the frozen pretrained encoder
python -m src.sanity_checks         # check attention shapes, patch indexing, IG completeness
python -m src.run_deletion --split val
python -m src.plot_results --run pretrained_val
```

Sanity check with a randomly initialised encoder:

```
python -m src.train_probe --random --seed 0
python -m src.run_deletion --split val --random --seed 0
python -m src.compare_models --a pretrained_val --b random_seed0_val                    # E1: rank similarity
python -m src.run_deletion --split val --scores-from random_seed0_val:attention         # E3: cross-model test
python -m src.plot_results --run pretrained_val
python -m src.top_patches --run pretrained_val       # do the top-ranked patches lie on the pet? are they high-norm tokens?
```

Use `--split test` only for the final numbers.

## Layout

| Path | Contents |
|---|---|
| `src/config.py` | Paths and constants |
| `src/data.py` | Dataset download, fixed train/val split, cached 224×224 images, mean fill colour |
| `src/models.py` | DeiT-Small wrapper (inputs in [0, 1]), linear head loading, attention recorder |
| `src/attribution.py` | Ranking methods: attention, rollout, vanilla gradient, Gradient × Input, Integrated Gradients, random |
| `src/masking.py` | Covering patches with the mean colour |
| `src/metrics.py` | Logit, margin, probability and accuracy changes; bootstrap intervals |
| `src/train_probe.py` | Linear probe training |
| `src/run_deletion.py` | The deletion experiment |
| `src/plot_results.py` | Figures and a markdown results table |
| `src/compare_models.py` | Trained vs. random-init ranking similarity (E1) |
| `src/top_patches.py` | Where the top-ranked patches lie: share of pet (trimaps) and token norm |
| `src/sanity_checks.py` | Pipeline checks |
| `splits/` | The fixed train/val split |
| `results/` | Summaries (CSV, JSON, markdown); `results/raw/` holds large per-image outputs and is not tracked |
| `figures/` | Generated figures |

## Status

Work in progress: the core experiments are done on both the validation and the test split; the report is still to come. [PLAN.md](PLAN.md) (in Chinese) has the schedule, the experiment design and the preliminary results.

## References

- Adebayo et al. (2018). Sanity Checks for Saliency Maps. NeurIPS.
- Darcet et al. (2024). Vision Transformers Need Registers. ICLR.
- Touvron et al. (2021). Training data-efficient image transformers & distillation through attention. ICML.
- Parkhi et al. (2012). Cats and Dogs. CVPR.
