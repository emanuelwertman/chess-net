"""SE-ResNet policy+value network (DESIGN.md section 5)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NUM_PLANES, POLICY_SIZE


class SEBlock(nn.Module):
    """Leela-style squeeze-excite producing a per-channel scale and bias."""

    def __init__(self, channels: int, ratio: int):
        super().__init__()
        hidden = max(channels // ratio, 1)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, 2 * channels)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        s = self.fc2(F.relu(self.fc1(s)))
        w, b = s.split(self.channels, dim=1)
        return torch.sigmoid(w)[:, :, None, None] * x + b[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, se_ratio: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.bn2.weight)
        self.se = SEBlock(channels, se_ratio) if se_ratio and se_ratio > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.se is not None:
            y = self.se(y)
        return F.relu(y + x)


class ChessResNet(nn.Module):
    def __init__(self, blocks=20, channels=256, se_ratio=4, in_planes=NUM_PLANES,
                 policy_planes=73, value_channels=32, value_hidden=128):
        super().__init__()
        self.policy_planes = policy_planes
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(*[ResidualBlock(channels, se_ratio) for _ in range(blocks)])
        self.policy_conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(channels)
        self.policy_conv2 = nn.Conv2d(channels, policy_planes, 3, padding=1, bias=True)
        self.value_conv = nn.Conv2d(channels, value_channels, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_channels)
        self.value_fc1 = nn.Linear(value_channels * 64, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 3)

    def forward(self, x: torch.Tensor):
        h = self.blocks(self.stem(x))
        p = self.policy_conv2(F.relu(self.policy_bn(self.policy_conv1(h))))
        # [B,73,8,8] -> index plane*64 + rank*8 + file (matches encoding.move_to_index)
        p = p.reshape(p.shape[0], -1)
        v = F.relu(self.value_bn(self.value_conv(h))).flatten(1)
        v = self.value_fc2(F.relu(self.value_fc1(v)))
        return p, v


_MODEL_KEYS = ("blocks", "channels", "se_ratio", "in_planes", "policy_planes", "value_channels", "value_hidden")


def build_model(cfg_model: dict) -> ChessResNet:
    kw = {k: cfg_model[k] for k in _MODEL_KEYS if k in cfg_model and cfg_model[k] is not None}
    return ChessResNet(**kw)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def strip_state_dict_prefixes(sd: dict) -> dict:
    """Remove ``_orig_mod.`` (torch.compile) and ``module.`` (DDP) prefixes anywhere they appear leading."""
    out = {}
    for k, v in sd.items():
        changed = True
        while changed:
            changed = False
            for pre in ("_orig_mod.", "module."):
                if k.startswith(pre):
                    k = k[len(pre):]
                    changed = True
        out[k] = v
    return out


def load_exported(path, device="cpu"):
    """Load export.pt -> (model in eval mode on ``device``, model_config)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    model = build_model(cfg)
    model.load_state_dict(strip_state_dict_prefixes(ck["state_dict"]))
    model.to(device).eval()
    return model, cfg
