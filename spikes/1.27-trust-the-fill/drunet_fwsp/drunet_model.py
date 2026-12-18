#!/usr/bin/env python3
"""
Pure-PyTorch 1-channel DRUNet matching `deepinv/drunet` (`drunet_gray.pth`, BSD-3-Clause).

Architecture follows Kai Zhang's DPIR / DeepInverse DRUNet:
  - Input: [x, sigma_map] concatenated along channel dim (2 channels for grayscale)
  - 4-scale U-Net with channel widths (64, 128, 256, 512), 4 bias-free ResBlocks per scale,
    stride-2 conv downsampling, 2x2 ConvTranspose upsampling, and a linear 3x3 bias-free
    readout conv (`m_tail`: Conv2d(64, 1, kernel_size=3, padding=1, bias=False)).

Also exposes `forward_with_features` returning both output and penultimate `(B, 64, H, W)`
features feeding `m_tail`, plus exact `state_dict_sha256` verification for strict per-image
weight reset auditing.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DRUNET_GRAY_URL = "https://huggingface.co/deepinv/drunet/resolve/main/drunet_gray.pth?download=true"
DRUNET_GRAY_FILE_SHA256 = "e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4"
DRUNET_LICENSE = "BSD-3-Clause (deepinv/drunet; architecture from cszn/DPIR MIT)"
DEFAULT_CACHE_PATH = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "drunet_gray.pth"


class ResBlock(nn.Module):
    """Bias-free Conv-ReLU-Conv residual block matching `deepinv.models.drunet.ResBlock`."""

    def __init__(self, channels: int):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res(x)


class DRUNetGray(nn.Module):
    """1-channel noise-level-aware DRUNet (`deepinv/drunet_gray.pth`, strict=True compatible)."""

    def __init__(self, nc: tuple[int, int, int, int] = (64, 128, 256, 512), nb: int = 4):
        super().__init__()
        # in_channels = 1 image + 1 noise_level_map = 2
        self.m_head = nn.Conv2d(2, nc[0], kernel_size=3, stride=1, padding=1, bias=False)

        self.m_down1 = nn.Sequential(
            *[ResBlock(nc[0]) for _ in range(nb)],
            nn.Conv2d(nc[0], nc[1], kernel_size=2, stride=2, padding=0, bias=False),
        )
        self.m_down2 = nn.Sequential(
            *[ResBlock(nc[1]) for _ in range(nb)],
            nn.Conv2d(nc[1], nc[2], kernel_size=2, stride=2, padding=0, bias=False),
        )
        self.m_down3 = nn.Sequential(
            *[ResBlock(nc[2]) for _ in range(nb)],
            nn.Conv2d(nc[2], nc[3], kernel_size=2, stride=2, padding=0, bias=False),
        )
        self.m_body = nn.Sequential(*[ResBlock(nc[3]) for _ in range(nb)])

        self.m_up3 = nn.Sequential(
            nn.ConvTranspose2d(nc[3], nc[2], kernel_size=2, stride=2, padding=0, bias=False),
            *[ResBlock(nc[2]) for _ in range(nb)],
        )
        self.m_up2 = nn.Sequential(
            nn.ConvTranspose2d(nc[2], nc[1], kernel_size=2, stride=2, padding=0, bias=False),
            *[ResBlock(nc[1]) for _ in range(nb)],
        )
        self.m_up1 = nn.Sequential(
            nn.ConvTranspose2d(nc[1], nc[0], kernel_size=2, stride=2, padding=0, bias=False),
            *[ResBlock(nc[0]) for _ in range(nb)],
        )
        self.m_tail = nn.Conv2d(nc[0], 1, kernel_size=3, stride=1, padding=1, bias=False)

    def _build_sigma_map(self, x: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
        if isinstance(sigma, torch.Tensor):
            s = sigma.to(device=x.device, dtype=x.dtype)
            if s.ndim == 0:
                return torch.full((x.size(0), 1, x.size(2), x.size(3)), float(s.item()), device=x.device, dtype=x.dtype)
            if s.shape == (x.size(0), 1, x.size(2), x.size(3)):
                return s
            if s.shape == (x.size(0),):
                return s.view(x.size(0), 1, 1, 1).expand(-1, 1, x.size(2), x.size(3))
            raise ValueError(f"Unsupported sigma tensor shape: {tuple(s.shape)}")
        return torch.full((x.size(0), 1, x.size(2), x.size(3)), float(sigma), device=x.device, dtype=x.dtype)

    def _forward_unet_features(self, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        feat = x + x1
        out = self.m_tail(feat)
        return out, feat

    def forward_with_features(
        self,
        x: torch.Tensor,
        sigma: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run DRUNet and return `(denoised_out, penultimate_feat)` matching input HxW."""
        sigma_map = self._build_sigma_map(x, sigma)
        x0 = torch.cat((x, sigma_map), dim=1)
        _, _, h, w = x0.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x0 = F.pad(x0, (0, pad_w, 0, pad_h), mode="reflect")
        out, feat = self._forward_unet_features(x0)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
            feat = feat[:, :, :h, :w]
        return out, feat

    def forward(self, x: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_features(x, sigma)
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_drunet_weights(weights_path: Path | str | None = None, verify_sha: bool = True) -> Path:
    """Return local path to `drunet_gray.pth`, downloading if missing and verifying SHA-256."""
    p = Path(weights_path) if weights_path is not None else DEFAULT_CACHE_PATH
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".pth.part")
        urllib.request.urlretrieve(DRUNET_GRAY_URL, tmp)
        tmp.replace(p)
    if verify_sha:
        digest = sha256_file(p)
        if digest != DRUNET_GRAY_FILE_SHA256:
            raise RuntimeError(
                f"drunet_gray.pth SHA-256 mismatch: expected {DRUNET_GRAY_FILE_SHA256}, got {digest}"
            )
    return p


def state_dict_sha256(model: nn.Module) -> str:
    """Exact deterministic SHA-256 digest over all parameter tensors in sorted key order (CPU fp32 bytes)."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def load_pretrained_drunet(
    device: str | torch.device | None = None,
    weights_path: Path | str | None = None,
) -> tuple[DRUNetGray, str, Path]:
    """Load frozen pretrained 1-ch DRUNet and return `(model, frozen_state_sha256, weights_path)`."""
    if device is None:
        dev = torch.device(
            "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)
    p = ensure_drunet_weights(weights_path=weights_path, verify_sha=True)
    model = DRUNetGray()
    sd = torch.load(p, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(dev)
    frozen_sha = state_dict_sha256(model)
    return model, frozen_sha, p
