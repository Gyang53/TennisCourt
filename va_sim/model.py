"""VA policy: a short camera-frame history + proprio state -> normalized action.

The eval harness imports this module and calls ``VAPolicy(meta)``; a checkpoint is
``{"model": state_dict, "meta": {"T", "H", "W", "state_dim", "action_dim", ...}}``.
Frames arrive as ``(B, T, 3, H, W)`` float32 in ``[0, 1]`` (no further image
normalization) and the output is ``(B, 3)`` in the dataset's normalized action
units (``[-1, 1]``, the teacher's envelope).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Architecture defaults are stored in the checkpoint meta so a saved policy can
# be rebuilt by ``VAPolicy(meta)`` without importing training code.
ARCH_DEFAULTS = {
    "stem_pool": 8,
    "channels": (24, 32),
    "pool": (3, 4),
    "hidden": 640,
    "state_hidden": 64,
    "head_hidden": 256,
}


def _conv_bn(cin: int, cout: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, 1, kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FrameEncoder(nn.Module):
    """Shared per-frame CNN: 192x256 -> 24x32 -> pooled descriptor.

    At ~3 m the ball is only ~9 px across (VACam), so the stem is a non-overlapping
    max pool of 8x8 input blocks.  Max pooling keeps the ball's bright pixel
    instead of averaging it away, and the 24x32 grid gives ~6 cm position bins at
    that range -- enough for the policy, while the whole 16-frame window stays
    well under a 50 Hz CPU budget.  Both average and max pooling are kept at the
    readout: mean keeps the scene, max keeps the small ball blob undiluted.
    """

    def __init__(self, stem_pool: int, channels: tuple[int, ...],
                 pool: tuple[int, int]):
        super().__init__()
        layers = []
        cin = 3
        for cout in channels:
            layers.append(_conv_bn(cin, cout, 3))
            cin = cout
        self.net = nn.Sequential(*layers)
        self.stem_pool = int(stem_pool)
        self.pool = tuple(int(p) for p in pool)
        self.out_dim = cin * self.pool[0] * self.pool[1] * 2

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        feat = F.max_pool2d(frames, self.stem_pool)
        feat = self.net(feat)
        avg = F.adaptive_avg_pool2d(feat, self.pool).flatten(1)
        mx = F.adaptive_max_pool2d(feat, self.pool).flatten(1)
        return torch.cat([avg, mx], dim=1)


class VAPolicy(nn.Module):
    """Frames ``(B,T,3,H,W)`` + state ``(B,state_dim)`` -> action ``(B,action_dim)``.

    ``meta`` must carry ``T``, ``H``, ``W`` and may carry ``state_dim``,
    ``action_dim``, ``state_mean``/``state_std`` (proprio normalization measured
    on the training split) and ``arch`` (any subset of ``ARCH_DEFAULTS``).
    ``ball_state_masked: true`` (plus optional ``ball_state_dims``, default
    ``[6, state_dim]``) hides the privileged ball channels after normalization,
    so the checkpoint is a deployable proprio + camera policy; the mask is part
    of the model, not the training loop, and therefore also applies at eval.
    """

    def __init__(self, meta: dict):
        super().__init__()
        meta = dict(meta)
        self.T = int(meta["T"])
        self.H = int(meta["H"])
        self.W = int(meta["W"])
        self.state_dim = int(meta.get("state_dim", 12))
        self.action_dim = int(meta.get("action_dim", 3))
        self.ball_state_masked = bool(meta.get("ball_state_masked", False))
        dims = meta.get("ball_state_dims", (6, self.state_dim))
        dims = tuple(int(v) for v in dims)
        if len(dims) != 2 or not 0 <= dims[0] <= dims[1] <= self.state_dim:
            raise ValueError(f"ball_state_dims must slice [0, {self.state_dim}]")
        self.ball_state_dims = dims
        arch = dict(ARCH_DEFAULTS)
        arch.update(meta.get("arch") or {})
        arch["channels"] = tuple(int(c) for c in arch["channels"])
        arch["pool"] = tuple(int(p) for p in arch["pool"])
        self.arch = arch

        self.encoder = FrameEncoder(arch["stem_pool"], arch["channels"], arch["pool"])
        hidden = int(arch["hidden"])
        self.proj = nn.Sequential(nn.Linear(self.encoder.out_dim, hidden),
                                  nn.ReLU(inplace=True))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.state_mlp = nn.Sequential(
            nn.Linear(self.state_dim, arch["state_hidden"]),
            nn.ReLU(inplace=True),
            nn.Linear(arch["state_hidden"], arch["state_hidden"]),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + arch["state_hidden"], arch["head_hidden"]),
            nn.ReLU(inplace=True),
            nn.Linear(arch["head_hidden"], self.action_dim),
            nn.Tanh(),
        )

        mean = meta.get("state_mean")
        std = meta.get("state_std")
        mean = torch.zeros(self.state_dim) if mean is None else torch.as_tensor(mean, dtype=torch.float32)
        std = torch.ones(self.state_dim) if std is None else torch.as_tensor(std, dtype=torch.float32)
        if mean.numel() != self.state_dim or std.numel() != self.state_dim:
            raise ValueError(f"state_mean/state_std must have {self.state_dim} entries")
        self.register_buffer("state_mean", mean.clamp(min=-1e6, max=1e6))
        self.register_buffer("state_std", std.clamp(min=1e-3, max=1e6))

    def forward(self, frames: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        batch, steps = frames.shape[0], frames.shape[1]
        feat = self.encoder(frames.reshape(batch * steps, *frames.shape[2:]))
        feat = self.proj(feat).reshape(batch, steps, -1)
        hidden, _ = self.gru(feat)
        state_in = (state - self.state_mean) / self.state_std
        if self.ball_state_masked:
            lo, hi = self.ball_state_dims
            state_in = torch.cat([state_in[:, :lo], torch.zeros_like(state_in[:, lo:hi]),
                                  state_in[:, hi:]], dim=1)
        return self.head(torch.cat([hidden[:, -1], self.state_mlp(state_in)], dim=1))
