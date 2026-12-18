"""Paths and constants shared by the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
FIGURES_DIR = ROOT / "figures"
SPLIT_FILE = ROOT / "splits" / "trainval_split_seed0.json"

MODEL_NAME = "deit_small_patch16_224"
NUM_CLASSES = 37

# Bicubic resize to 256, centre crop to 224 (crop ratio 0.875), as in the DeiT paper's evaluation.
# timm's default for these weights is 0.9; the linear head is trained on our preprocessing either way.
RESIZE_SIZE = 256
IMAGE_SIZE = 224
PATCH_SIZE = 16
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE  # 14
NUM_PATCHES = GRID_SIZE * GRID_SIZE  # 196

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Integrated Gradients steps. On 64 val images, 128 steps ranks patches almost like 256 steps
# (Spearman 0.99, top-25% overlap 0.96); 32 steps does not (0.95, 0.89).
IG_STEPS = 128

# A patch token counts as high-norm ("register", Darcet et al., 2024) when its norm entering the
# last block is above this multiple of the image's median token norm. Fixed on the validation set
# (about 4 such tokens per image) before the register-removal test was run.
REGISTER_RATIO = 2.0
