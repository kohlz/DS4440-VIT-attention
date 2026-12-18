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

**One command for everything.** `reproduce.py` runs the whole pipeline in order and produces every number and figure in the report ([docs/report/report.md](docs/report/report.md)):

```
python reproduce.py                  # test split, as in the report (about 2–3 hours on one RTX 5070 Ti)
python reproduce.py --split val      # the same on the validation split
python reproduce.py --dry-run        # list the 20 steps and their commands
python reproduce.py --analysis-only  # redo tables and figures from results/raw/ without the long GPU runs
python reproduce.py --from-step 9    # resume after an interruption
```

The individual steps, for running them by hand:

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

Follow-up tests on the high-norm ("register") tokens and on the attention of every block:

```
python -m src.run_deletion --split val --methods attention,attention_noreg,norm --name pretrained_val_registers --scores-from pretrained_val:integrated_gradients,pretrained_val:grad_x_input
python -m src.run_deletion --split val --name pretrained_val_layers --methods attention_l0,attention_l1,attention_l2,attention_l3,attention_l4,attention_l5,attention_l6,attention_l7,attention_l8,attention_l9,attention_l10,attention_l11
python -m src.top_patches --run pretrained_val_layers
python -m src.registers --run pretrained_val         # are the high-norm tokens still there after covering?
python -m src.run_deletion --split val --methods attention,occlusion --name pretrained_val_occlusion --scores-from pretrained_val:integrated_gradients,pretrained_val:grad_x_input,pretrained_val:gradient
python -m src.permute_attention --split val          # shuffle one block's attention while the model runs
python -m src.single_patch --split val               # single-patch effects; gradient x input vs. finite differences
python -m src.plot_followups --split val
```

Use `--split test` only for the final numbers.

## Layout

| Path | Contents |
|---|---|
| `src/config.py` | Paths and constants |
| `src/data.py` | Dataset download, fixed train/val split, cached 224×224 images, mean fill colour |
| `src/models.py` | DeiT-Small wrapper (inputs in [0, 1]), linear head loading, attention recorder |
| `src/attribution.py` | Ranking methods: attention (any block, optionally with high-norm tokens last), rollout, token norm, occlusion, vanilla gradient, Gradient × Input, Integrated Gradients, random |
| `src/masking.py` | Covering patches with the mean colour |
| `src/metrics.py` | Logit, margin, probability and accuracy changes; bootstrap intervals |
| `src/train_probe.py` | Linear probe training |
| `src/run_deletion.py` | The deletion experiment |
| `src/plot_results.py` | Figures and a markdown results table |
| `src/compare_models.py` | Trained vs. random-init ranking similarity (E1) |
| `src/top_patches.py` | Where the top-ranked patches lie: share of pet (trimaps) and token norm |
| `src/registers.py` | High-norm tokens before and after covering |
| `src/single_patch.py` | How much one patch matters; Gradient × Input against finite differences |
| `src/slide_figures.py` | Figures for the talk; one of them (register examples) is also in the report |
| `reproduce.py` | Runs the whole pipeline in order |
| `docs/report/` | The final report (`report.md`, built into a .docx by `build_report.py` with pandoc) |
| `src/permute_attention.py` | Shuffling or flattening one block's attention while the model runs (Jain & Wallace, 2019) |
| `src/plot_followups.py` | Figures and a table for the follow-up tests (registers, layers, occlusion, permutation) |
| `src/sanity_checks.py` | Pipeline checks |
| `splits/` | The fixed train/val split |
| `results/` | Summaries (CSV, JSON, markdown); `results/raw/` holds large per-image outputs and is not tracked |
| `figures/` | Generated figures |

## Status

Complete. The core experiments and the follow-ups (registers, every block's attention, occlusion, attention permutation) are done on both the validation and the test split, and the final report is in [docs/report/](docs/report/).

## References

- Adebayo et al. (2018). Sanity Checks for Saliency Maps. NeurIPS.
- Darcet et al. (2024). Vision Transformers Need Registers. ICLR.
- Jain & Wallace (2019). Attention is not Explanation. NAACL.
- Zeiler & Fergus (2014). Visualizing and Understanding Convolutional Networks. ECCV.
- Touvron et al. (2021). Training data-efficient image transformers & distillation through attention. ICML.
- Parkhi et al. (2012). Cats and Dogs. CVPR.
