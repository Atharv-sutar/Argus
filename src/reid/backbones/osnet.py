"""Omni-Scale Network (OSNet) for Person Re-Identification.

Reference:
    Zhou et al. Omni-Scale Feature Learning for Person Re-Identification. ICCV 2019.
    https://arxiv.org/abs/1905.00953
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import urllib.request
from typing import List, Optional
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Official & HuggingFace verified pretrained model URLs
OSNET_URLS = {
    "osnet_x0_25_msmt17": "https://huggingface.co/paulosantiago/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.pt",
    "osnet_x0_25_market": "https://huggingface.co/paulosantiago/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.pt",
    "osnet_x1_0_msmt17": "https://huggingface.co/paulosantiago/osnet_x1_0_msmt17/resolve/main/osnet_x1_0_msmt17.pt",
    "osnet_x1_0_market": "https://huggingface.co/paulosantiago/osnet_x1_0_msmt17/resolve/main/osnet_x1_0_msmt17.pt",
}

# Pinned SHA-256 digests verified prior to calling torch.load().
OSNET_SHA256 = {
    "osnet_x0_25_msmt17": "6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99",
    "osnet_x0_25_market": "6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99",
    "osnet_x1_0_msmt17": "b7d73dc67c016fd044e4027ff856019496392a7aca8fa0ed56d862a1632c1cf2",
    "osnet_x1_0_market": "b7d73dc67c016fd044e4027ff856019496392a7aca8fa0ed56d862a1632c1cf2",
}


class Conv1x1(nn.Module):
    """1x1 convolution + batchnorm + relu."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    """1x1 convolution + batchnorm (linear, no relu)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class Conv3x3(nn.Module):
    """3x3 convolution + batchnorm + relu."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class LightConv3x3(nn.Module):
    """Lightweight 3x3 convolution (1x1 conv + 3x3 depthwise conv)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False, groups=out_channels)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    """Channel-attention aggregation gate."""

    def __init__(self, in_channels: int, reduction_rate: int = 16) -> None:
        super().__init__()
        reduced_channels = max(1, in_channels // reduction_rate)
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.global_avgpool(x)
        w = self.relu(self.fc1(w))
        w = self.sigmoid(self.fc2(w))
        return x * w


class OSBlock(nn.Module):
    """Omni-scale residual block combining multi-scale stream receptive fields."""

    def __init__(self, in_channels: int, out_channels: int, bottleneck_reduction: int = 4) -> None:
        super().__init__()
        mid_channels = out_channels // bottleneck_reduction
        self.conv1 = Conv1x1(in_channels, mid_channels)

        # 4 multi-scale receptive field streams
        self.conv2a = LightConv3x3(mid_channels, mid_channels)
        self.conv2b = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2c = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2d = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )

        self.gate = ChannelGate(mid_channels)
        self.conv3 = Conv1x1Linear(mid_channels, out_channels)

        self.downsample = None
        if in_channels != out_channels:
            self.downsample = Conv1x1Linear(in_channels, out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x1 = self.conv1(x)

        x2a = self.conv2a(x1)
        x2b = self.conv2b(x1)
        x2c = self.conv2c(x1)
        x2d = self.conv2d(x1)

        # Per-stream omni-scale channel aggregation gates (summed AFTER gating)
        x2 = self.gate(x2a) + self.gate(x2b) + self.gate(x2c) + self.gate(x2d)
        x3 = self.conv3(x2)

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = self.relu(x3 + identity)
        return out


class OSNet(nn.Module):
    """OSNet person Re-Identification feature extraction backbone."""

    def __init__(
        self,
        blocks: List[int] = [2, 2, 2],
        channels: List[int] = [64, 256, 384, 512],
        feature_dim: int = 512,
        loss: str = "softmax",
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim

        # Initial conv layer
        self.conv1 = Conv7x7(3, channels[0], stride=2)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        # Stage 1
        self.conv2 = self._make_stage(channels[0], channels[1], blocks[0], is_last=False)

        # Stage 2
        self.conv3 = self._make_stage(channels[1], channels[2], blocks[1], is_last=False)

        # Stage 3
        self.conv4 = self._make_stage(channels[2], channels[3], blocks[2], is_last=True)

        # Final projection layers
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = self._construct_fc_layer(channels[3], feature_dim)

    def _construct_fc_layer(self, in_dim: int, out_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )

    def _make_stage(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        is_last: bool = False,
    ) -> nn.Sequential:
        layers: List[nn.Module] = [OSBlock(in_channels, out_channels)]
        for _ in range(1, num_blocks):
            layers.append(OSBlock(out_channels, out_channels))
        if not is_last:
            layers.append(
                nn.Sequential(
                    Conv1x1(out_channels, out_channels),
                    nn.AvgPool2d(2, stride=2),
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.conv1(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        v = self.global_avgpool(x)
        v = v.view(v.size(0), -1)
        feat = self.fc(v)
        return feat


class Conv7x7(nn.Module):
    """7x7 convolution + batchnorm + relu."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 7, stride=stride, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


def _compute_file_sha256(path: str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _verify_checkpoint_sha256(path: str, expected_sha256: str) -> bool:
    """Verify a checkpoint file matches its pinned SHA-256 digest."""
    expected = expected_sha256.strip().lower()
    if not expected:
        return False
    actual = _compute_file_sha256(path)
    return hmac.compare_digest(actual, expected)


def _download_verified_checkpoint(
    url: str,
    dest_path: str,
    expected_sha256: str,
    timeout_s: float = 60.0,
) -> bool:
    """Download checkpoint atomically and verify SHA-256 before moving into place."""
    if not url.lower().startswith("https://"):
        logger.warning(f"Refusing to download OSNet checkpoint over non-HTTPS URL: {url}")
        return False
    expected = expected_sha256.strip().lower()
    if not expected:
        return False

    tmp_path = f"{dest_path}.part"
    try:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        req = urllib.request.Request(url, headers={"User-Agent": "Argus-ReID/1.0"})
        hasher = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                hasher.update(chunk)

        actual = hasher.hexdigest().lower()
        if not hmac.compare_digest(actual, expected):
            raise ValueError(
                f"SHA-256 mismatch (got {actual[:12]}..., expected {expected[:12]}...)"
            )
        os.replace(tmp_path, dest_path)
        return True
    except Exception as e:
        logger.warning(f"Could not download verified OSNet weights from URL {url}: {e}")
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        return False


def _load_pretrained_weights(model: nn.Module, model_key: str, require_pretrained: bool = False) -> dict:
    """Loads state dict from SHA-256-verified local cache or HTTPS URL."""
    models_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(models_dir, exist_ok=True)

    local_path = os.path.join(models_dir, f"{model_key}.pt")
    expected_sha256: Optional[str] = OSNET_SHA256.get(model_key)
    state_dict = None
    source = "none"

    if not expected_sha256:
        logger.warning(f"Refusing to load unpinned OSNet checkpoint '{model_key}' (no SHA-256 configured).")
    else:
        if os.path.isfile(local_path):
            try:
                if _verify_checkpoint_sha256(local_path, expected_sha256):
                    state_dict = torch.load(local_path, map_location="cpu", weights_only=True)
                    source = local_path
                else:
                    logger.warning(f"SHA-256 mismatch for local OSNet checkpoint {local_path}; refusing to load.")
            except Exception as e:
                logger.warning(f"Failed loading local checkpoint {local_path}: {e}")

        if state_dict is None:
            url = OSNET_URLS.get(model_key)
            if url and _download_verified_checkpoint(url, local_path, expected_sha256):
                try:
                    if _verify_checkpoint_sha256(local_path, expected_sha256):
                        state_dict = torch.load(local_path, map_location="cpu", weights_only=True)
                        source = url
                    else:
                        logger.warning(f"SHA-256 mismatch after downloading OSNet checkpoint {local_path}; refusing to load.")
                except Exception as e:
                    logger.warning(f"Failed loading downloaded OSNet checkpoint from {url}: {e}")

    model_dict = model.state_dict()
    expected = len(model_dict)
    loaded = 0

    if state_dict is not None:
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        filtered_dict = {}
        for k, v in state_dict.items():
            k_clean = k.replace("module.", "")
            if k_clean in model_dict and model_dict[k_clean].shape == v.shape:
                filtered_dict[k_clean] = v

        loaded = len(filtered_dict)
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        logger.info(f"Loaded {loaded}/{expected} pretrained OSNet weights for '{model_key}'.")
    else:
        logger.warning(f"No pretrained weights loaded for '{model_key}'.")

    ok = (loaded == expected) and (expected > 0)
    report = {
        "loaded": loaded,
        "expected": expected,
        "source": source,
        "ok": ok,
    }
    model.weights_report = report

    if require_pretrained and not ok:
        raise RuntimeError(
            f"Pretrained weights required for '{model_key}', but failed to load properly. "
            f"Report: {report}"
        )
    return report


def osnet_x0_25(pretrained: bool = True, dataset: str = "msmt17", require_pretrained: bool = False) -> OSNet:
    """Instantiates lightweight OSNet-x0.25 model (~0.2M params, 512D output)."""
    model = OSNet(
        blocks=[2, 2, 2],
        channels=[16, 64, 96, 128],
        feature_dim=512,
    )
    if pretrained:
        _load_pretrained_weights(model, f"osnet_x0_25_{dataset}", require_pretrained=require_pretrained)
    else:
        model.weights_report = {"loaded": 0, "expected": len(model.state_dict()), "source": "random", "ok": False}
    return model


def osnet_x1_0(pretrained: bool = True, dataset: str = "msmt17", require_pretrained: bool = False) -> OSNet:
    """Instantiates standard OSNet-x1.0 model (~2.2M params, 512D output)."""
    model = OSNet(
        blocks=[2, 2, 2],
        channels=[64, 256, 384, 512],
        feature_dim=512,
    )
    if pretrained:
        _load_pretrained_weights(model, f"osnet_x1_0_{dataset}", require_pretrained=require_pretrained)
    else:
        model.weights_report = {"loaded": 0, "expected": len(model.state_dict()), "source": "random", "ok": False}
    return model


def build_osnet(model_name: str = "osnet_x0_25", pretrained: bool = True, require_pretrained: bool = False) -> OSNet:
    """Factory helper to build OSNet variants."""
    name = model_name.lower()
    if "x1_0" in name or "x1.0" in name:
        return osnet_x1_0(pretrained=pretrained, dataset="msmt17", require_pretrained=require_pretrained)
    elif "x0_25" in name or "x0.25" in name or "small" in name:
        return osnet_x0_25(pretrained=pretrained, dataset="msmt17", require_pretrained=require_pretrained)
    else:
        return osnet_x0_25(pretrained=pretrained, dataset="msmt17", require_pretrained=require_pretrained)

