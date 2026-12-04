"""VA policy: a near + far camera-frame history + proprio state -> normalized action.

Two streams see the same viewpoint at different resolutions.  The **near** stream
(``VACam`` 192x256) resolves the ball only in the last ~0.5 s.  The **far**
stream (``VAFarCam`` 640x1920, fovy 26) sees the ball from the serve at 20-25 m
(7-28 px) and supplies the early trajectory that the near stream lacks.

The eval harness imports this module and calls ``VAPolicy(meta)``; a checkpoint
is ``{"model": state_dict, "meta": {"T", "H", "W", "Hf", "Wf", "state_dim",
"action_dim", ...}}``.  Frames arrive as ``(B, T, 3, H, W)`` / ``(B, T, 3, Hf,
Wf)``, either float32 in ``[0, 1]`` or uint8 in ``[0, 255]``; the output is
``(B, 3)`` in the dataset's normalized action units (``[-1, 1]``, tanh).

The far stream is read once per step by the evaluator.  A full 1920x640 window
is 472 MB of uint8 for 8 rows x 16 frames, and the 4x4 max-pool stem that reads
it costs more than the whole CPU budget, so ``forward`` also accepts the far
stream already reduced by the stem: ``(B, T, 3, Hf // stem_pool, Wf // stem_pool)``
(``prepool_far`` applies exactly that reduction).  Both forms give the same
features; the prepooled one only skips re-reading the full image (the
evaluator's frame ring pools each new frame as it arrives).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Architecture defaults are stored in the checkpoint meta so a saved policy can
# be rebuilt by ``VAPolicy(meta)`` without importing training code.
ARCH_DEFAULTS = {
    # near stream: 192x256 -> 24x32 after the 8x8 stem (~6 cm bins at 3 m).
    "stem_pool": 8,
    "channels": (24, 32),
    "pool": (3, 4),
    # far stream: 640x1920 -> 160x480 after the 4x4 stem (a 7 px ball at 20 m
    # survives max pooling), then 4x4 -> 40x120 for the convolutions.  Two 3x3
    # blocks of 8/16 channels are what the 60 ms CPU budget allows at that
    # resolution (a 3x3 conv is ~4x slower per channel than the near stream's);
    # the (6, 24) readout keeps ~0.7 m lateral bins at 20 m.
    "far_stem_pool": 4,
    "far_channels": (8, 16),
    "far_map_pool": 4,
    "far_pool": (6, 24),
    # fusion + recurrence.
    "hidden": 512,
    "state_hidden": 64,
    "head_hidden": 256,
}


def prepool_far(frames: torch.Tensor, stem_pool: int = 4) -> torch.Tensor:
    """``(B, T, 3, Hf, Wf)`` -> ``(B, T, 3, Hf // stem_pool, Wf // stem_pool)``.

    ``VAPolicy.forward`` applies this itself; the evaluator can call it once per
    freshly rendered far band (8 rows = 30 MB) instead of re-reading a 472 MB
    uint8 window every control step.
    """
    b, t, c, h, w = frames.shape
    pooled = F.max_pool2d(frames.reshape(b * t, c, h, w), stem_pool)
    return pooled.reshape(b, t, c, h // stem_pool, w // stem_pool)


def _to_float(frames: torch.Tensor) -> torch.Tensor:
    """uint8 ``[0, 255]`` -> float ``[0, 1]``; float frames pass through.

    Called *after* the max-pool stems so the conversion only reads and writes the
    pooled resolution (a 1920x640 uint8 window would otherwise become a 1.9 GB
    float tensor before the stem could shrink it).
    """
    if frames.dtype == torch.uint8:
        return frames.float().div_(255.0)
    return frames


def _conv_bn(cin: int, cout: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, 1, kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FrameEncoder(nn.Module):
    """Near per-frame CNN: 192x256 -> 24x32 -> pooled descriptor.

    At ~3 m the ball is only ~9 px across (VACam), so the stem is a non-overlapping
    max pool of 8x8 input blocks.  Max pooling keeps the ball's bright pixel
    instead of averaging it away, and the 24x32 grid gives ~6 cm position bins at
    that range.  Both average and max pooling are kept at the readout: mean keeps
    the scene, max keeps the small ball blob undiluted.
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
        if frames.dtype == torch.uint8 and frames.device.type != "cpu":
            frames = _to_float(frames)  # uint8 pooling is CPU-only
        feat = _to_float(F.max_pool2d(frames, self.stem_pool))
        feat = self.net(feat)
        avg = F.adaptive_avg_pool2d(feat, self.pool).flatten(1)
        mx = F.adaptive_max_pool2d(feat, self.pool).flatten(1)
        return torch.cat([avg, mx], dim=1)


class FarEncoder(nn.Module):
    """Far per-frame CNN over the already stem-pooled band (160x480 -> descriptor).

    The ball is 7-28 px in the 1920x640 band, i.e. 1.75-7 px after the 4x4 stem.
    A second 4x4 max pool keeps the brightest pixel of every 16x16 input block
    (the ball stays a lit cell instead of a sub-pixel average) and cuts the
    convolution cost by 16x; the (6, 24) max+avg readout then keeps ~0.7 m
    lateral bins along the 20-25 m flight, which is where the far stream earns
    its keep.
    """

    def __init__(self, channels: tuple[int, ...], map_pool: int,
                 pool: tuple[int, int]):
        super().__init__()
        layers = []
        cin = 3
        for cout in channels:
            layers.append(_conv_bn(cin, cout, 3))
            cin = cout
        self.net = nn.Sequential(*layers)
        self.map_pool = int(map_pool)
        self.pool = tuple(int(p) for p in pool)
        self.out_dim = cin * self.pool[0] * self.pool[1] * 2

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dtype == torch.uint8 and frames.device.type != "cpu":
            frames = _to_float(frames)  # uint8 pooling is CPU-only
        feat = _to_float(F.max_pool2d(frames, self.map_pool))
        feat = self.net(feat)
        avg = F.adaptive_avg_pool2d(feat, self.pool).flatten(1)
        mx = F.adaptive_max_pool2d(feat, self.pool).flatten(1)
        return torch.cat([avg, mx], dim=1)


class VAPolicy(nn.Module):
    """Near ``(B,T,3,H,W)`` + far ``(B,T,3,Hf,Wf)`` + state ``(B,state_dim)`` -> action.

    ``meta`` must carry ``T``, ``H``, ``W`` and may carry ``Hf``/``Wf`` (default
    640/1920), ``state_dim``, ``action_dim``, ``state_mean``/``state_std``
    (proprio normalization measured on the training split) and ``arch`` (any
    subset of ``ARCH_DEFAULTS``).  ``ball_state_masked: true`` (plus optional
    ``ball_state_dims``, default ``[6, state_dim]``) hides the privileged ball
    channels after normalization, so the checkpoint is a deployable proprio +
    camera policy; the mask is part of the model, not the training loop, and
    therefore also applies at eval.
    """

    def __init__(self, meta: dict):
        super().__init__()
        meta = dict(meta)
        self.T = int(meta["T"])
        self.H = int(meta["H"])
        self.W = int(meta["W"])
        self.Hf = int(meta.get("Hf", 640))
        self.Wf = int(meta.get("Wf", 1920))
        self.state_dim = int(meta.get("state_dim", 12))
        self.action_dim = int(meta.get("action_dim", 3))
        # Interception-point head: ``(x, y, t_remaining, valid_logit)`` in the
        # normalized units below.  ``0`` = a plain action checkpoint.
        self.goal_dim = int(meta.get("goal_dim", 0))
        # "goal": (x, y, t_remaining, valid); "ball": ball rel pos /5, vel /20.
        self.goal_kind = str(meta.get("goal_kind", "goal"))
        self.goal_scale = tuple(float(v) for v in meta.get("goal_scale", (5.0, 5.0, 4.0)))
        self.goal_mid = tuple(float(v) for v in meta.get("goal_mid", (0.0, 0.0, 0.0)))
        self.ball_state_masked = bool(meta.get("ball_state_masked", False))
        dims = meta.get("ball_state_dims", (6, self.state_dim))
        dims = tuple(int(v) for v in dims)
        if len(dims) != 2 or not 0 <= dims[0] <= dims[1] <= self.state_dim:
            raise ValueError(f"ball_state_dims must slice [0, {self.state_dim}]")
        self.ball_state_dims = dims
        arch = dict(ARCH_DEFAULTS)
        arch.update(meta.get("arch") or {})
        for key in ("channels", "far_channels", "pool", "far_pool"):
            arch[key] = tuple(int(c) for c in arch[key])
        self.arch = arch
        self.far_stem_pool = int(arch["far_stem_pool"])
        if self.Hf % self.far_stem_pool or self.Wf % self.far_stem_pool:
            raise ValueError(f"far {self.Hf}x{self.Wf} is not divisible by "
                             f"far_stem_pool={self.far_stem_pool}")
        self.far_h = self.Hf // self.far_stem_pool
        self.far_w = self.Wf // self.far_stem_pool

        self.encoder = FrameEncoder(arch["stem_pool"], arch["channels"], arch["pool"])
        self.far_encoder = FarEncoder(arch["far_channels"], arch["far_map_pool"],
                                      arch["far_pool"])
        hidden = int(arch["hidden"])
        self.fuse = nn.Sequential(
            nn.Linear(self.encoder.out_dim + self.far_encoder.out_dim, hidden),
            nn.ReLU(inplace=True),
        )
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
        if self.goal_dim:
            self.goal_head = nn.Sequential(
                nn.Linear(hidden + arch["state_hidden"], arch["head_hidden"]),
                nn.ReLU(inplace=True),
                nn.Linear(arch["head_hidden"], self.goal_dim),
            )

        mean = meta.get("state_mean")
        std = meta.get("state_std")
        mean = torch.zeros(self.state_dim) if mean is None else torch.as_tensor(mean, dtype=torch.float32)
        std = torch.ones(self.state_dim) if std is None else torch.as_tensor(std, dtype=torch.float32)
        if mean.numel() != self.state_dim or std.numel() != self.state_dim:
            raise ValueError(f"state_mean/state_std must have {self.state_dim} entries")
        self.register_buffer("state_mean", mean.clamp(min=-1e6, max=1e6))
        self.register_buffer("state_std", std.clamp(min=1e-3, max=1e6))

    def _far_frames(self, far: torch.Tensor) -> torch.Tensor:
        """Apply the 4x4 max-pool stem unless the caller already did.

        Pooling before the uint8 -> float conversion keeps the stem read at 0.23
        MB/frame instead of a 3.7 MB/frame float copy.
        """
        h, w = far.shape[-2], far.shape[-1]
        if (h, w) == (self.Hf, self.Wf):
            if far.dtype == torch.uint8 and far.device.type != "cpu":
                far = _to_float(far)  # uint8 pooling is CPU-only
            far = F.max_pool2d(far, self.far_stem_pool)
        elif (h, w) != (self.far_h, self.far_w):
            raise ValueError(f"far frames must be {(self.Hf, self.Wf)} or the "
                             f"{(self.far_h, self.far_w)} prepooled form, got {(h, w)}")
        return far

    def forward(self, near: torch.Tensor, far: torch.Tensor, state: torch.Tensor,
                with_goal: bool = False):
        """Actions ``(B, action_dim)``; with ``with_goal`` also ``(B, goal_dim)``."""
        batch, steps = near.shape[0], near.shape[1]
        near = near.reshape(batch * steps, *near.shape[2:])
        far = self._far_frames(far.reshape(batch * steps, *far.shape[2:]))
        fused = self.fuse(torch.cat([self.encoder(near), self.far_encoder(far)], dim=1))
        hidden, _ = self.gru(fused.reshape(batch, steps, -1))
        state_in = (state - self.state_mean) / self.state_std
        if self.ball_state_masked:
            lo, hi = self.ball_state_dims
            state_in = torch.cat([state_in[:, :lo], torch.zeros_like(state_in[:, lo:hi]),
                                  state_in[:, hi:]], dim=1)
        feat = torch.cat([hidden[:, -1], self.state_mlp(state_in)], dim=1)
        action = self.head(feat)
        if not with_goal:
            return action
        if not self.goal_dim:
            raise RuntimeError("checkpoint has no goal head (meta goal_dim is 0)")
        return action, self.goal_head(feat)
