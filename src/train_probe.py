"""Train the 37-way linear head on frozen DeiT-Small features (a linear probe).

    python -m src.train_probe                    # ImageNet-pretrained encoder
    python -m src.train_probe --random --seed 0  # randomly initialised encoder

The epoch is chosen by validation accuracy, so the saved val_acc is optimistic; test_acc is the
unbiased number. There is no weight decay: the best epoch comes early (epoch 10 for the pretrained
encoder), and AdamW decay between 1e-4 and 0.1 left every result unchanged.
"""
import argparse
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .data import load_images, mean_color, to_unit
from .models import create_model, head_path, model_tag


@torch.no_grad()
def extract_features(model, images, device, batch_size=256, flip=False):
    """[CLS] features (N, 384) of cached uint8 images; `flip` mirrors the images horizontally."""
    features = []
    for start in range(0, len(images), batch_size):
        x = to_unit(images[start:start + batch_size], device)
        if flip:
            x = x.flip(-1)
        features.append(model.features(x).float())
    return torch.cat(features)


@torch.no_grad()
def accuracy(model, data, device, batch_size=256):
    """Top-1 accuracy of the full model on cached images."""
    correct = 0
    for start in range(0, len(data["images"]), batch_size):
        x = to_unit(data["images"][start:start + batch_size], device)
        prediction = model(x).argmax(1).cpu()
        correct += (prediction == data["labels"][start:start + batch_size]).sum().item()
    return correct / len(data["images"])


def train_linear(train_x, train_y, val_x, val_y, epochs, lr=1e-3, batch_size=256, seed=0):
    """Adam with a cosine schedule. Returns the epoch with the best validation accuracy."""
    torch.manual_seed(seed)
    head = nn.Linear(train_x.shape[1], config.NUM_CLASSES).to(train_x.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    steps = epochs * ((len(train_x) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    best = {"val_acc": -1.0}
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(train_x), device=train_x.device)
        for start in range(0, len(train_x), batch_size):
            batch = order[start:start + batch_size]
            loss = F.cross_entropy(head(train_x[batch]), train_y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        with torch.no_grad():
            val_acc = (head(val_x).argmax(1) == val_y).float().mean().item()
        if val_acc > best["val_acc"]:
            state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            best = {"val_acc": val_acc, "epoch": epoch, "state_dict": state}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random", action="store_true", help="use a randomly initialised encoder")
    parser.add_argument("--seed", type=int, default=0, help="initialisation seed of the random encoder")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    pretrained = not args.random
    tag = model_tag(pretrained, args.seed)

    data = {name: load_images(name) for name in ("train", "val", "test")}
    mean_color()  # computed once from the training split and saved to results/mean_color.json
    model = create_model(pretrained=pretrained, seed=args.seed, load_head=False, device=device)

    # Training features: every training image plus its mirror image.
    train_images = data["train"]["images"]
    train_x = torch.cat([
        extract_features(model, train_images, device),
        extract_features(model, train_images, device, flip=True),
    ])
    train_y = data["train"]["labels"].repeat(2).to(device)
    val_x = extract_features(model, data["val"]["images"], device)
    val_y = data["val"]["labels"].to(device)

    # Standardise with training statistics, then fold that into the layer so the head takes raw features.
    mu, sigma = train_x.mean(0), train_x.std(0).clamp_min(1e-6)
    best = train_linear((train_x - mu) / sigma, train_y, (val_x - mu) / sigma, val_y, args.epochs, seed=args.seed)
    print(f"best val acc {best['val_acc']:.4f} (epoch {best['epoch']})")

    weight = best["state_dict"]["weight"] / sigma
    bias = best["state_dict"]["bias"] - weight @ mu
    summary = {"model": tag, "weight_decay": 0.0, "epoch": best["epoch"], "epochs": args.epochs}
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {"weight": weight.cpu(), "bias": bias.cpu()}, **summary}, head_path(tag))

    # Evaluate the saved head inside the full model, from the images.
    full_model = create_model(pretrained=pretrained, seed=args.seed, load_head=True, device=device)
    summary["val_acc"] = accuracy(full_model, data["val"], device)
    summary["test_acc"] = accuracy(full_model, data["test"], device)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"probe_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
