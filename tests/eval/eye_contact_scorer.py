"""Independent eye-contact scorer used to evaluate EyeContactCPP output.

Model: rehg-lab/eye-contact-cnn (Chong et al., 2020), a ResNet-50 that outputs
an eye-contact logit; sigmoid(score) > 0.9 is considered confident contact.
Weights are loaded with ``weights_only=True`` so the pickle cannot run code.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np
import torch
import torch.nn as nn

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + residual)


class _EyeContactResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc_theta = nn.Linear(2048, 34)
        self.fc_phi = nn.Linear(2048, 34)
        self.fc_ec = nn.Linear(2048, 1)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4),
            )
        layers = [_Bottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * 4
        layers += [_Bottleneck(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc_ec(x)


class EyeContactScorer:
    def __init__(self, weights: pathlib.Path):
        self.model = _EyeContactResNet()
        try:
            state = torch.load(str(weights), map_location="cpu", weights_only=True)
        except Exception:  # Python 2 pickle needs latin1 decoding of byte strings
            state = torch.load(str(weights), map_location="cpu", weights_only=True, encoding="latin1")
        own = self.model.state_dict()
        loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in loaded and not k.endswith("num_batches_tracked")]
        if missing:
            raise RuntimeError(f"eye-contact weights missing {len(missing)} tensors, e.g. {missing[:3]}")
        own.update(loaded)
        self.model.load_state_dict(own)
        self.model.eval()
        torch.set_num_threads(4)

    @staticmethod
    def expand_box(left: float, top: float, right: float, bottom: float, w: int, h: int) -> tuple[int, int, int, int]:
        """Same expansion as the original demo (20% sides, 20% top/bottom)."""
        bw, bh = right - left, bottom - top
        left, right = left - bw * 0.2, right + bw * 0.2
        top, bottom = top - bh * 0.2, bottom + bh * 0.2
        return (max(0, int(left)), max(0, int(top)), min(w, int(right)), min(h, int(bottom)))

    @torch.no_grad()
    def score(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
        l, t, r, b = box
        face = frame_bgr[t:b, l:r]
        if face.size == 0:
            return float("nan")
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        # torchvision Resize(224) (short side) + CenterCrop(224)
        hh, ww = rgb.shape[:2]
        s = 224.0 / min(hh, ww)
        rgb = cv2.resize(rgb, (max(224, round(ww * s)), max(224, round(hh * s))), interpolation=cv2.INTER_LINEAR)
        y0 = (rgb.shape[0] - 224) // 2
        x0 = (rgb.shape[1] - 224) // 2
        rgb = rgb[y0:y0 + 224, x0:x0 + 224].astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - _MEAN) / _STD).transpose(2, 0, 1)).unsqueeze(0)
        return float(torch.sigmoid(self.model(x)).item())
