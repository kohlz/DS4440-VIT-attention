"""DeiT-Small with a 37-way linear head that takes images in [0, 1], plus attention recording."""
import timm
import torch
import torch.nn as nn

from . import config


class PetClassifier(nn.Module):
    """Wraps the timm model so that inputs are images in [0, 1]. Covering patches and taking
    gradients then both happen in the same pixel space."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1))

    def normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, x):
        """Raw logits, shape (B, 37)."""
        return self.backbone(self.normalize(x))

    def features(self, x):
        """The 384-d [CLS] feature after the final LayerNorm, i.e. the input of the linear head."""
        tokens = self.backbone.forward_features(self.normalize(x))
        return self.backbone.forward_head(tokens, pre_logits=True)


def model_tag(pretrained, seed):
    return "pretrained" if pretrained else f"random_seed{seed}"


def head_path(tag):
    return config.CHECKPOINT_DIR / f"head_{tag}.pt"


def create_model(pretrained=True, seed=0, load_head=True, device="cuda"):
    """Frozen DeiT-Small. `pretrained=False` gives timm's random initialisation for `seed`.
    With `load_head`, the linear head trained by `src.train_probe` is loaded."""
    torch.manual_seed(seed)
    backbone = timm.create_model(config.MODEL_NAME, pretrained=pretrained, num_classes=config.NUM_CLASSES)
    for block in backbone.blocks:
        # The fused attention kernel never materialises the attention matrix, so it could not be recorded.
        block.attn.fused_attn = False
    if load_head:
        state = torch.load(head_path(model_tag(pretrained, seed)), map_location="cpu")
        backbone.head.load_state_dict(state["state_dict"])
    model = PetClassifier(backbone).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


class AttentionRecorder:
    """Records attention probabilities (after the softmax) while the model runs.

    `cls_rows[i]` is block i's [CLS] query row for every head, shape (B, heads, 197).
    With `keep_full`, `full[i]` is block i's head-averaged attention matrix (B, 197, 197).
    """

    def __init__(self, model, layers=None, keep_full=False):
        self.blocks = model.backbone.blocks
        n = len(self.blocks)
        self.layers = list(range(n)) if layers is None else [layer % n for layer in layers]
        self.keep_full = keep_full
        self.cls_rows, self.full = {}, {}
        self._handles = []

    def __enter__(self):
        for i in self.layers:
            self._handles.append(self.blocks[i].attn.attn_drop.register_forward_hook(self._make_hook(i)))
        return self

    def _make_hook(self, i):
        def hook(module, inputs, output):
            # clone() so the stored row does not keep the whole attention tensor alive
            self.cls_rows[i] = output[:, :, 0, :].detach().clone()
            if self.keep_full:
                self.full[i] = output.detach().mean(dim=1)
        return hook

    def __exit__(self, *exc_info):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return False
