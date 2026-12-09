"""Oxford-IIIT Pet: the stratified train/val split, cached 224x224 images and the mean fill colour."""
import json

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm

from . import config

# Every experiment uses these exact 224x224 images, so the model's patch grid and the masks line up.
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(config.RESIZE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(config.IMAGE_SIZE),
    transforms.PILToTensor(),
])


def load_official(split):
    """The official torchvision dataset, `split` in {"trainval", "test"}."""
    return OxfordIIITPet(config.DATA_DIR, split=split, target_types="category", download=False)


def get_split(seed=0, val_fraction=0.2):
    """Stratified train/val split of the official trainval set. Saved on first use so it never changes."""
    if config.SPLIT_FILE.exists():
        split = json.loads(config.SPLIT_FILE.read_text())
        if (split["seed"], split["val_fraction"]) != (seed, val_fraction):
            raise ValueError(f"{config.SPLIT_FILE} was made with seed {split['seed']} and val_fraction "
                             f"{split['val_fraction']}, not {seed} and {val_fraction}")
        return split
    labels = np.array(load_official("trainval")._labels)
    train_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=val_fraction, stratify=labels, random_state=seed
    )
    split = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train": sorted(int(i) for i in train_idx),
        "val": sorted(int(i) for i in val_idx),
    }
    config.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.SPLIT_FILE.write_text(json.dumps(split))
    return split


def load_images(name):
    """Cached uint8 images (N, 3, 224, 224), labels (N,), dataset indices and class names for
    `name` in {"train", "val", "test"}. The cache is built on first use; its file name records the
    resize and crop sizes, so changing either builds a new cache instead of reusing the old one."""
    path = config.CACHE_DIR / f"{name}_resize{config.RESIZE_SIZE}_crop{config.IMAGE_SIZE}.pt"
    if path.exists():
        return torch.load(path)
    if name == "test":
        dataset = load_official("test")
        indices = list(range(len(dataset)))
    else:
        dataset = load_official("trainval")
        indices = get_split()[name]
    images = torch.empty((len(indices), 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=torch.uint8)
    labels = torch.empty(len(indices), dtype=torch.long)
    for row, index in enumerate(tqdm(indices, desc=f"caching {name}")):
        image, label = dataset[index]
        images[row] = EVAL_TRANSFORM(image)
        labels[row] = label
    data = {
        "images": images,
        "labels": labels,
        "indices": torch.tensor(indices),
        "classes": list(dataset.classes),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data


def mean_color():
    """Per-channel mean of the training images in [0, 1]: the colour used to cover patches."""
    path = config.RESULTS_DIR / "mean_color.json"
    sizes = {"resize_size": config.RESIZE_SIZE, "image_size": config.IMAGE_SIZE}
    if path.exists():
        saved = json.loads(path.read_text())
        if all(saved.get(key) == value for key, value in sizes.items()):
            return torch.tensor(saved["rgb"])
    images = load_images("train")["images"]
    total = torch.zeros(3, dtype=torch.float64)
    for start in range(0, len(images), 256):
        total += images[start:start + 256].double().sum(dim=(0, 2, 3))
    rgb = (total / (len(images) * config.IMAGE_SIZE ** 2) / 255).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rgb": rgb, "source": "train split after the eval transform", **sizes}, indent=2))
    return torch.tensor(rgb)


def to_unit(images, device):
    """uint8 images -> float images in [0, 1] on `device`."""
    return images.to(device, non_blocking=True).float().div_(255)


def main():
    """Download the dataset (about 800 MB), fix the split, cache all images and compute the fill colour."""
    for split in ("trainval", "test"):
        OxfordIIITPet(config.DATA_DIR, split=split, target_types="category", download=True)
    for name in ("train", "val", "test"):
        print(name, tuple(load_images(name)["images"].shape))
    print("mean colour", [round(v, 4) for v in mean_color().tolist()])


if __name__ == "__main__":
    main()
