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

## Status

Work in progress. [PLAN.md](PLAN.md) has the schedule and experiment design.

## References

- Adebayo et al. (2018). Sanity Checks for Saliency Maps. NeurIPS.
- Touvron et al. (2021). Training data-efficient image transformers & distillation through attention. ICML.
- Parkhi et al. (2012). Cats and Dogs. CVPR.
