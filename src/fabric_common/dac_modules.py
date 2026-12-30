"""Custom module of this project: CGDF (channel-gated dual fusion).

The other two replacements of the DAC variants come straight from Ultralytics and need no code here:
  A: ultralytics.nn.modules.ADown(c1, c2)           (YOLOv9)  - replaces Conv(s=2)
  D: ultralytics.nn.modules.C2fCIB(c1, c2, n, ...)  (YOLOv10) - replaces C3k2
Every module keeps the input/output channels of the YOLO11n layer it replaces, so the rest of the
network (and its pretrained weights) is unchanged. Where a detail is open it is marked "ASSUMPTION".
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.conv import Conv  # noqa: F401
except ImportError:  # fresh Kaggle session: install ultralytics instead of failing at `import fabric_common.pipeline`
    from .env import ensure_ultralytics
    ensure_ultralytics()
    from ultralytics.nn.modules.conv import Conv


class SpatialGate(nn.Module):
    """sigmoid(conv_k([mean_c(x), max_c(x)])) - CBAM-style spatial attention map (B,1,H,W)."""

    def __init__(self, k: int = 7):
        super().__init__()
        self.cv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        return self.act(self.cv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class CGDF(nn.Module):
    """Channel-gated dual fusion; replaces Concat([deep, shallow]) in the neck, same output channels.

    x = cat(inputs); y = x * CA(x); y = y * SpatialGate7(y); out = x + y (residual)
    CA = sigmoid(Conv1x1(SiLU(Conv1x1(GAP(x))))), reduction r.
    ASSUMPTION: residual connection (keeps weak defects from being fully suppressed) and r=16.
    """

    def __init__(self, c: int, dimension: int = 1, r: int = 16, k: int = 7, residual: bool = True):
        super().__init__()
        self.d = dimension
        hidden = max(c // r, 8)
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, hidden, 1), nn.SiLU(),
                                nn.Conv2d(hidden, c, 1), nn.Sigmoid())
        self.sa = SpatialGate(k)
        self.residual = residual

    def forward(self, x):
        x = torch.cat(x, self.d) if isinstance(x, (list, tuple)) else x
        y = x * self.ca(x)
        y = y * self.sa(y)
        return x + y if self.residual else y
