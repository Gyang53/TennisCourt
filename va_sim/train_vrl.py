"""PPO with a camera encoder on ``tc_catch_wheel_narrow/mujoco`` -- visual RL.

Supports two architectures:
* ``v1`` (legacy): stacked RGB frames + 4x max-pool stem + 12-d state (kept only
  for loading old checkpoints).
* ``v2`` (default): true pure-vision recurrent policy with zero privileged ball
  state in the actor.  Both near (192x256) and far (212x480) streams consume
  6-channel ``[cur - 0.5, cur - prev]`` inputs through GroupNorm CNNs with
  differentiable top-k spatial readout + 2D ball-localization auxiliary loss,
  fused with 6-d robot proprioception in a GRU(256).  The critic is asymmetric
  (training-only privileged 12-d state).

    PY=/home/yangg/data/miniforge3/envs/ms/bin/python
    $PY va_sim/train_vrl.py --arch v2 --far --bg-dr --dr --photo-aug \
        --bc-weight 2.0 --aux-weight 2.0 --envs 16 --steps 128 --iters 400 \
        --radius 0.5 --serve-speed 12 16 --out va_sim/runs/vrl_v2_bgdr/ppo.pt
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval", REPO / "va_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RUNS = Path(__file__).resolve().parent / "runs"
STEM_POOL = 4
DEFAULT_T = 4


# ----------------------------------------------------------- v1 legacy policy
class VRLPolicy(nn.Module):
    """Legacy v1 policy: Frames ``(B, T*3, H, W)`` in [0,1] + proprio -> Gaussian."""

    def __init__(self, meta: dict):
        super().__init__()
        self.T = int(meta.get("T", DEFAULT_T))
        self.H = int(meta.get("H", 192))
        self.W = int(meta.get("W", 256))
        self.state_dim = int(meta.get("state_dim", 12))
        self.action_dim = int(meta.get("action_dim", 3))
        self.obs = str(meta.get("obs", "pixels"))
        self.stem = int(meta.get("stem", STEM_POOL))
        self.far = bool(meta.get("far", False))
        self._meta = dict(meta)
        self.far_h = int(meta.get("far_h", 427))
        self.far_w = int(meta.get("far_w", 1280))
        hidden = int(meta.get("hidden", 256))
        if self.obs == "pixels":
            cin = 3 * self.T
            h, w = self.H // self.stem, self.W // self.stem
            self.features = nn.Sequential(
                nn.Conv2d(cin, 32, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Flatten(),
            )
            with torch.no_grad():
                n = self.features(torch.zeros(1, cin, h, w)).shape[1]
            extra = 0
            if self.far:
                self.far_features = nn.Sequential(
                    nn.MaxPool2d(2),
                    nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(4),
                    nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(inplace=True),
                )
                extra = 32 * 6 * 12 * 2
                self.far_head = nn.Sequential(nn.Linear(extra, 128), nn.ReLU(inplace=True))
                extra = 128
            self.fuse = nn.Sequential(nn.Linear(n + 64 + extra, hidden),
                                      nn.ReLU(inplace=True))
        else:
            self.fuse = nn.Sequential(nn.Linear(6 + 64, hidden),
                                      nn.ReLU(inplace=True))
        self.state_mlp = nn.Sequential(nn.Linear(self.state_dim, 64), nn.ReLU(inplace=True))
        self.register_buffer("state_mean", torch.zeros(self.state_dim))
        self.register_buffer("state_std", torch.ones(self.state_dim))
        self.body = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.mean = nn.Linear(hidden, self.action_dim)
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), -2.0))
        self.terminal_head = bool(meta.get("terminal_head", False))
        if self.terminal_head:
            self.term_gate = nn.Linear(hidden, 1)
            self.term_head = nn.Sequential(
                nn.Linear(hidden, 64), nn.ReLU(inplace=True),
                nn.Linear(64, self.action_dim))
            nn.init.zeros_(self.term_gate.weight)
            nn.init.zeros_(self.term_gate.bias)
            nn.init.zeros_(self.term_head[-1].weight)
            nn.init.zeros_(self.term_head[-1].bias)

    def trunk(self, obs, state, far=None):
        state = (state - self.get_buffer("state_mean")) / self.get_buffer("state_std")
        if self.obs == "pixels":
            feat = self.features(obs)
            if self.far:
                band = self.far_features(far)
                avg = F.adaptive_avg_pool2d(band, (6, 12)).flatten(1)
                mx = F.adaptive_max_pool2d(band, (6, 12)).flatten(1)
                feat = torch.cat([feat, self.far_head(torch.cat([avg, mx], 1))], 1)
        else:
            feat = obs
        h = self.fuse(torch.cat([feat, self.state_mlp(state)], dim=1))
        return self.body(h)

    def residual(self, h):
        return torch.sigmoid(self.term_gate(h)) * self.term_head(h)

    def mu(self, h):
        base = self.mean(h)
        return base + self.residual(h) if self.terminal_head else base

    def forward(self, obs, state, far=None):
        h = self.trunk(obs, state, far)
        return torch.tanh(self.mu(h)), self.value(h).squeeze(-1)

    def distribution(self, obs, state, far=None):
        h = self.trunk(obs, state, far)
        mu = self.mu(h)
        return torch.distributions.Normal(torch.tanh(mu), self.log_std.exp()), self.value(h).squeeze(-1)

    def act(self, obs, state, far=None, deterministic: bool = False) -> torch.Tensor:
        dist, _ = self.distribution(obs, state, far)
        if deterministic:
            return dist.mean
        return dist.sample().clamp(-1.0, 1.0)


# ----------------------------------------------------------- v2 pure-vision policy
class CamEncoder(nn.Module):
    """6-ch ``[cur - 0.5, cur - prev]`` -> GroupNorm CNN -> top-k spatial bottleneck (13-d)."""

    OUT_DIM = 13

    def __init__(self, topk: int = 25, grad_ckpt: bool = False):
        super().__init__()
        self.topk = int(topk)
        self.grad_ckpt = bool(grad_ckpt)
        self.backbone = nn.Sequential(
            nn.Conv2d(6, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
            nn.Conv2d(48, 48, 3, stride=1, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
            nn.Conv2d(48, 32, 3, stride=1, padding=1), nn.GroupNorm(8, 32), nn.SiLU(inplace=True),
        )
        self.ball_head = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.ball_head.weight, std=0.01)
        nn.init.constant_(self.ball_head.bias, -3.0)
        self.ball_feat_proj = nn.Sequential(
            nn.Linear(32, 8), nn.LayerNorm(8), nn.SiLU(inplace=True),
        )
        self._grid_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _grids(self, gh: int, gw: int, device: torch.device):
        key = (gh, gw, str(device))
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        gu = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * (2.0 / gw) - 1.0
        gv = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * (2.0 / gh) - 1.0
        grid_v, grid_u = torch.meshgrid(gv, gu, indexing="ij")
        pair = (grid_u.reshape(-1), grid_v.reshape(-1))
        self._grid_cache[key] = pair
        return pair

    def _forward_impl(self, x: torch.Tensor):
        feat = self.backbone(x)                  # (B, 32, Gh, Gw)
        heat = self.ball_head(feat).float()      # (B, 1, Gh, Gw)
        b, _, gh, gw = heat.shape
        grid_u, grid_v = self._grids(gh, gw, heat.device)

        flat_logits = heat.reshape(b, -1)
        k = min(self.topk, flat_logits.shape[1])
        vals, idx = flat_logits.topk(k, dim=1)   # (B, k)
        w = torch.softmax(vals, dim=1)
        vis_prob = torch.sigmoid(vals[:, 0])

        u_sel = grid_u[idx]
        v_sel = grid_v[idx]
        u_ball = (w * u_sel).sum(dim=1)
        v_ball = (w * v_sel).sum(dim=1)
        std_u = ((w * (u_sel - u_ball[:, None]).square()).sum(dim=1) + 1e-6).sqrt()
        std_v = ((w * (v_sel - v_ball[:, None]).square()).sum(dim=1) + 1e-6).sqrt()

        feat_flat = feat.float().reshape(b, 32, -1).transpose(1, 2)  # (B, Gh*Gw, 32)
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, 32)
        local_feat = (w.unsqueeze(-1) * feat_flat.gather(1, idx_exp)).sum(dim=1)
        ball_feat = vis_prob[:, None] * self.ball_feat_proj(local_feat)

        vec = torch.cat([
            (u_ball * vis_prob)[:, None],
            (v_ball * vis_prob)[:, None],
            vis_prob[:, None],
            std_u[:, None],
            std_v[:, None],
            ball_feat,
        ], dim=1)
        return vec, heat, u_ball, v_ball, vis_prob

    def forward(self, x: torch.Tensor):
        if self.grad_ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class VRLPolicyV2(nn.Module):
    """Pure-vision recurrent actor + asymmetric privileged critic."""

    def __init__(self, meta: dict):
        super().__init__()
        self.T = 2
        self.H = int(meta.get("H", 192))
        self.W = int(meta.get("W", 256))
        self.state_dim = 6
        self.action_dim = int(meta.get("action_dim", 3))
        self.obs = "pixels"
        self.stereo = bool(meta.get("stereo", False))
        self.stereo_world = bool(meta.get("stereo_world", False))
        self.far = False if self.stereo else bool(meta.get("far", False))
        self.far_h = int(meta.get("far_h", 212))
        self.far_w = int(meta.get("far_w", 480))
        self.stereo_render = tuple(meta.get("stereo_render", (360, 480)))
        self.stereo_crop = tuple(meta.get("stereo_crop", (148, 360)))
        self.stereo_h = int(meta.get("stereo_h", 212))
        self.stereo_w = int(meta.get("stereo_w", 480))
        self.baseline = float(meta.get("stereo_baseline", 0.60))
        self.stereo_fovy = float(meta.get("stereo_fovy", 57.1))
        self.cam_pitch = math.radians(float(meta.get("cam_pitch_deg", 10.0)))
        cam_xy = meta.get("cam_xy", (-0.28, 0.75))
        self.cam_xy = (float(cam_xy[0]), float(cam_xy[1]))
        self.gru_dim = int(meta.get("hidden", 256))
        self._meta = dict(meta)

        if self.stereo:
            use_ckpt = bool(meta.get("grad_ckpt", True))
            self.near_enc = CamEncoder(grad_ckpt=use_ckpt)
            self.far_enc = None
            self.stereo_enc = CamEncoder(grad_ckpt=use_ckpt)
            in_dim = CamEncoder.OUT_DIM * 3 + (9 if self.stereo_world else 6) + self.state_dim
        else:
            self.near_enc = CamEncoder()
            self.far_enc = CamEncoder() if self.far else None
            self.stereo_enc = None
            in_dim = (CamEncoder.OUT_DIM * (2 if self.far else 1)) + self.state_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.SiLU(inplace=True),
        )
        self.gru = nn.GRU(128, self.gru_dim)
        self.out_norm = nn.LayerNorm(self.gru_dim)
        self.mean = nn.Linear(self.gru_dim, self.action_dim)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), -2.0))

        # Training-only asymmetric critic (consumes detached GRU output + 12-d state)
        self.critic = nn.Sequential(
            nn.Linear(self.gru_dim + 12, 256), nn.LayerNorm(256), nn.SiLU(inplace=True),
            nn.Linear(256, 128), nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        # Training-only 3D ballistic state head (forces GRU to filter 2D rays into 3D)
        self.aux_ball3d = nn.Linear(self.gru_dim, 6)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.gru_dim), dtype=torch.float32, device=device)

    def _stereo_geom_features(self, u_l: torch.Tensor, v_l: torch.Tensor, vis_l: torch.Tensor,
                              u_r: torch.Tensor, v_r: torch.Tensor, vis_r: torch.Tensor,
                              prop_6: torch.Tensor | None = None):
        raw_h, raw_w = float(self.stereo_render[0]), float(self.stereo_render[1])
        crop_top = float(self.stereo_crop[0])
        f_px = raw_h / (2.0 * math.tan(math.radians(self.stereo_fovy) / 2.0))
        u_l_px = (u_l + 1.0) * (self.stereo_w * 0.5) - 0.5
        u_r_px = (u_r + 1.0) * (self.stereo_w * 0.5) - 0.5
        v_l_px = (v_l + 1.0) * (self.stereo_h * 0.5) - 0.5 + crop_top
        v_r_px = (v_r + 1.0) * (self.stereo_h * 0.5) - 0.5 + crop_top
        disp_px = u_l_px - u_r_px
        dv_px = v_l_px - v_r_px
        stereo_valid = (
            vis_l * vis_r
            * torch.sigmoid((disp_px - 4.0) * 0.5)
            * torch.exp(-((dv_px / 8.0).square()))
        )
        inv_depth = disp_px.clamp(0.0, 350.0) / (f_px * self.baseline)
        depth_m = (f_px * self.baseline) / disp_px.clamp(min=8.0)
        u_mid = 0.5 * (u_l_px + u_r_px)
        v_mid = 0.5 * (v_l_px + v_r_px)
        x_cam = depth_m * (u_mid - raw_w * 0.5) / f_px
        y_cam = -depth_m * (v_mid - raw_h * 0.5) / f_px
        geom = torch.stack([
            stereo_valid,
            inv_depth * stereo_valid,
            (depth_m / 20.0) * stereo_valid,
            (x_cam / 5.0) * stereo_valid,
            (y_cam / 5.0) * stereo_valid,
            (dv_px / 20.0).clamp(-2.0, 2.0) * vis_l * vis_r,
        ], dim=1)
        if self.stereo_world:
            if prop_6 is None:
                raise ValueError('prop_6 is required when stereo_world=True')
            prop_6 = prop_6[:, :6]
            sin_y, cos_y = prop_6[:, 4], prop_6[:, 5]
            cam_pitch = self.cam_pitch
            cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
            cam_y, cam_z = self.cam_xy
            p_base_x = -x_cam
            p_base_y = sp * y_cam - cp * depth_m + cam_y
            p_base_z = cp * y_cam + sp * depth_m + cam_z
            rel_wx = cos_y * p_base_x - sin_y * p_base_y
            rel_wy = sin_y * p_base_x + cos_y * p_base_y
            rel_wz = p_base_z
            geom = torch.cat([
                geom,
                torch.stack([
                    (rel_wx / 5.0) * stereo_valid,
                    (rel_wy / 5.0) * stereo_valid,
                    (rel_wz / 5.0) * stereo_valid,
                ], dim=1),
            ], dim=1)
        return geom, depth_m

    def _encode_frames(self, near_6: torch.Tensor, aux_6,
                       prop_6: torch.Tensor | None = None):
        if prop_6 is not None:
            prop_6 = prop_6[:, :6]
        amp = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
               if near_6.is_cuda else contextlib.nullcontext())
        if self.stereo:
            left_6, right_6 = aux_6
            with amp:
                near_vec, near_heat, near_u, near_v, near_vis = self.near_enc(near_6)
                if self.training and self.stereo_enc.grad_ckpt:
                    sl_vec, sl_heat, sl_u, sl_v, sl_vis = self.stereo_enc(left_6)
                    sr_vec, sr_heat, sr_u, sr_v, sr_vis = self.stereo_enc(right_6)
                else:
                    b = left_6.shape[0]
                    st_vec, st_heat, st_u, st_v, st_vis = self.stereo_enc(
                        torch.cat([left_6, right_6], dim=0))
                    sl_vec, sr_vec = st_vec[:b], st_vec[b:]
                    sl_heat, sr_heat = st_heat[:b], st_heat[b:]
                    sl_u, sr_u = st_u[:b], st_u[b:]
                    sl_v, sr_v = st_v[:b], st_v[b:]
                    sl_vis, sr_vis = st_vis[:b], st_vis[b:]
            geom_vec, depth_m = self._stereo_geom_features(
                sl_u.float(), sl_v.float(), sl_vis.float(),
                sr_u.float(), sr_v.float(), sr_vis.float(),
                prop_6=prop_6)
            vis_vec = torch.cat([near_vec.float(), sl_vec.float(), sr_vec.float(), geom_vec], dim=1)
            return vis_vec, {
                "near_heat": near_heat, "near_u": near_u, "near_v": near_v, "near_vis": near_vis,
                "sl_heat": sl_heat, "sl_u": sl_u, "sl_v": sl_v, "sl_vis": sl_vis,
                "sr_heat": sr_heat, "sr_u": sr_u, "sr_v": sr_v, "sr_vis": sr_vis,
                "stereo_depth_m": depth_m,
            }
        with amp:
            near_vec, near_heat, near_u, near_v, near_vis = self.near_enc(near_6)
            if self.far:
                far_vec, far_heat, far_u, far_v, far_vis = self.far_enc(aux_6)
                vis_vec = torch.cat([near_vec, far_vec], dim=1)
            else:
                far_heat = far_u = far_v = far_vis = None
                vis_vec = near_vec
        return vis_vec.float(), {
            "near_heat": near_heat, "near_u": near_u, "near_v": near_v, "near_vis": near_vis,
            "far_heat": far_heat, "far_u": far_u, "far_v": far_v, "far_vis": far_vis,
        }

    def step_act(self, near_6: torch.Tensor, far_6: torch.Tensor | None,
                 prop: torch.Tensor, h: torch.Tensor, deterministic: bool = False):
        """Single control-step actor forward.  Defensively slices ``prop[:, :6]``."""
        prop_6 = prop[:, :6]
        vis_vec, aux = self._encode_frames(near_6, far_6, prop_6=prop_6)
        x = self.in_proj(torch.cat([vis_vec, prop_6], dim=1)).unsqueeze(0)
        out, h_next = self.gru(x, h)
        h_out = self.out_norm(out.squeeze(0))
        mu = torch.tanh(self.mean(h_out))
        if deterministic:
            action = mu
        else:
            dist = torch.distributions.Normal(mu, self.log_std.exp())
            action = dist.sample().clamp(-1.0, 1.0)
        aux["h_out"] = h_out
        return action, h_next, aux

    def step_dist_value(self, near_6: torch.Tensor, far_6: torch.Tensor | None,
                        priv_12: torch.Tensor, h: torch.Tensor):
        """Single rollout step returning ``(dist, value, h_next)``."""
        prop_6 = priv_12[:, :6]
        vis_vec, _ = self._encode_frames(near_6, far_6, prop_6=prop_6)
        x = self.in_proj(torch.cat([vis_vec, prop_6], dim=1)).unsqueeze(0)
        out, h_next = self.gru(x, h)
        h_out = self.out_norm(out.squeeze(0))
        mu = torch.tanh(self.mean(h_out))
        dist = torch.distributions.Normal(mu, self.log_std.exp())
        value = self.critic(torch.cat([h_out.detach(), priv_12], dim=1)).squeeze(-1)
        return dist, value, h_next

    def step_value(self, h_out: torch.Tensor, priv_12: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([h_out.detach(), priv_12], dim=1)).squeeze(-1)

    def eval_sequence(self, near_6_seq: torch.Tensor, far_6_seq,
                      prop_6_seq: torch.Tensor, priv_12_seq: torch.Tensor,
                      done_prev_seq: torch.Tensor, h0: torch.Tensor):
        """Batched BPTT over ``(L, B, ...)`` chunks, resetting ``h`` on ``done_prev``."""
        L, B = near_6_seq.shape[:2]
        near_flat = near_6_seq.reshape(L * B, *near_6_seq.shape[2:])
        if self.stereo:
            sl_seq, sr_seq = far_6_seq
            aux_flat = (
                sl_seq.reshape(L * B, *sl_seq.shape[2:]),
                sr_seq.reshape(L * B, *sr_seq.shape[2:]),
            )
        else:
            aux_flat = far_6_seq.reshape(L * B, *far_6_seq.shape[2:]) if self.far else None
        prop_6 = prop_6_seq[..., :6]
        vis_flat, aux = self._encode_frames(
            near_flat, aux_flat, prop_6=prop_6.reshape(L * B, 6))
        vis_seq = vis_flat.reshape(L, B, -1)
        x = self.in_proj(torch.cat([vis_seq, prop_6], dim=-1))   # (L, B, 128)

        h = h0
        outs = []
        for t in range(L):
            mask = (1.0 - done_prev_seq[t]).view(1, B, 1)
            h = h * mask
            out_t, h = self.gru(x[t:t + 1], h)
            outs.append(out_t[0])
        h_seq = self.out_norm(torch.stack(outs, dim=0))          # (L, B, 256)
        mu = torch.tanh(self.mean(h_seq))
        dist = torch.distributions.Normal(mu, self.log_std.exp())
        values = self.critic(torch.cat([h_seq.detach(), priv_12_seq], dim=-1)).squeeze(-1)
        aux["ball3d"] = self.aux_ball3d(h_seq)
        return dist, values, aux


def build_vrl_policy(meta: dict) -> nn.Module:
    """Instantiate VRLPolicyV2 (``arch == 'v2'``) or legacy VRLPolicy."""
    if str(meta.get("arch", "v1")) == "v2":
        return VRLPolicyV2(meta)
    return VRLPolicy(meta)


# ------------------------------------------------------------------ helpers
def prepool(frames: torch.Tensor, stem: int) -> torch.Tensor:
    """``(B, T, 3, H, W)`` float [0,1] -> ``(B, T*3, H//stem, W//stem)``."""
    b, t, c, h, w = frames.shape
    pooled = F.max_pool2d(frames.reshape(b * t, c, h, w), stem)
    return pooled.reshape(b, t * c, h // stem, w // stem)


def compute_gae(rewards, values, dones, gamma: float, lam: float):
    """GAE over ``(steps, envs)`` tensors."""
    T, N = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        next_value = values[t + 1] if t + 1 < values.shape[0] else torch.zeros_like(last)
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values[:-1]


def heatmap_loc_loss(logits: torch.Tensor, pred_u: torch.Tensor, pred_v: torch.Tensor,
                     u_gt: torch.Tensor, v_gt: torch.Tensor, vis_gt: torch.Tensor,
                     ignore_mask: torch.Tensor | None = None,
                     sigma_cells: float = 1.5) -> torch.Tensor:
    """CentreNet focal loss + SmoothL1 coordinate regression on visible frames."""
    b, _, gh, gw = logits.shape
    device = logits.device
    cx = (u_gt + 1.0) * (gw * 0.5) - 0.5
    cy = (v_gt + 1.0) * (gh * 0.5) - 0.5
    yy = torch.arange(gh, dtype=torch.float32, device=device).view(1, gh, 1)
    xx = torch.arange(gw, dtype=torch.float32, device=device).view(1, 1, gw)
    gauss = torch.exp(-((xx - cx.view(-1, 1, 1)) ** 2
                        + (yy - cy.view(-1, 1, 1)) ** 2) / (2.0 * sigma_cells * sigma_cells))
    pos_mask = (vis_gt > 0.5).float().view(-1, 1, 1)
    target = (gauss * pos_mask).unsqueeze(1)

    p = torch.sigmoid(logits.float()).clamp(1e-4, 1.0 - 1e-4)
    pos = target
    neg = 1.0 - target
    pos_loss = -5.0 * pos * (1.0 - p) ** 2 * torch.log(p)
    neg_loss = -neg * (p ** 2) * torch.log(1.0 - p)
    if ignore_mask is not None:
        keep = (~ignore_mask).float().view(-1, 1, 1, 1)
        pos_loss = pos_loss * keep
        neg_loss = neg_loss * keep
        pos_mass = (pos * keep).sum().clamp_min(10.0)
    else:
        pos_mass = pos.sum().clamp_min(10.0)
    focal = (pos_loss.sum() + neg_loss.sum()) / pos_mass

    vis_valid = vis_gt > 0.5
    if ignore_mask is not None:
        vis_valid = vis_valid & (~ignore_mask)
    if vis_valid.any():
        pred_uv = torch.stack([pred_u[vis_valid], pred_v[vis_valid]], dim=-1)
        gt_uv = torch.stack([u_gt[vis_valid], v_gt[vis_valid]], dim=-1)
        coord_loss = 2.0 * F.smooth_l1_loss(pred_uv, gt_uv, beta=0.05)
    else:
        coord_loss = logits.new_zeros(())
    return focal + coord_loss


def photo_augment_chunk(seq_6: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Photometric augmentation on ``(L, B, 6, H, W)`` where channels are ``[cur-0.5, cur-prev]``."""
    L, B = seq_6.shape[:2]
    dev = seq_6.device
    cur = seq_6[:, :, :3] + 0.5
    diff = seq_6[:, :, 3:]
    # Per-chunk-env color gain & brightness shift so diff scales cleanly by gain
    gain = torch.empty((1, B, 3, 1, 1), device=dev, dtype=seq_6.dtype).uniform_(0.70, 1.30)
    bias = torch.empty((1, B, 3, 1, 1), device=dev, dtype=seq_6.dtype).uniform_(-0.18, 0.18)
    cur_aug = (cur * gain + bias).clamp(0.0, 1.0) - 0.5
    diff_aug = (diff * gain).clamp(-1.0, 1.0)
    noise_std = float(torch.empty((), device=dev).uniform_(0.0, 0.03).item())
    if noise_std > 0.0:
        cur_aug = (cur_aug + torch.randn_like(cur_aug) * noise_std).clamp(-0.5, 0.5)
        diff_aug = (diff_aug + torch.randn_like(diff_aug) * (noise_std * 1.4)).clamp(-1.0, 1.0)
    return torch.cat([cur_aug, diff_aug], dim=2)


def _project_targets(cam, bpos_w: np.ndarray, H: int, W: int,
                     min_depth: float, max_depth: float):
    """Project world ball centers into normalized ``[-1, 1]`` coords and visibility masks."""
    u, v, s = cam.project_world(bpos_w)
    in_bounds = (s > min_depth) & (s < max_depth) & (u >= 0.0) & (u < W) & (v >= 0.0) & (v < H)
    u_norm = np.where(in_bounds, (u + 0.5) * (2.0 / W) - 1.0, 0.0).astype(np.float32)
    v_norm = np.where(in_bounds, (v + 0.5) * (2.0 / H) - 1.0, 0.0).astype(np.float32)
    vis = in_bounds.astype(np.float32)
    return u_norm, v_norm, vis, s


# ------------------------------------------------------------------ trainers
def _train_v2(args, ev) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.far and args.far_height == 720 and args.far_width == 1280:
        far_h_req, far_w_req = 360, 480
    else:
        far_h_req, far_w_req = args.far_height, args.far_width
    far_pool2 = 1 if (args.far_pool2 == 2 and far_h_req <= 360) else args.far_pool2
    far_every = args.far_every if args.far_every != 2 else 1

    cfg, override, params, act_cfg = ev.build_cfg(
        args.seed,
        tuple(args.radius_range) if args.radius_range is not None else args.radius,
        args.serve_speed, phys_dr=args.dr_phys,
        phys_seed=args.dr_seed, phys_strength=args.dr_phys_strength,
        backend=args.backend)
    env, state = ev.make_env(cfg, override, args.envs)
    import catch_tasks.manager_terms as met

    bg_dr = None
    if args.bg_dr:
        from dr_bg import DynamicBgDR

        bg_dr = DynamicBgDR(seed=args.scene_seed, n_groups=args.bg_groups)
        print(f"[vrl-v2] dynamic textured bg DR seed={args.scene_seed} groups={args.bg_groups}",
              flush=True)

    dr = None
    if args.dr:
        from dr import DomainRand

        dr = DomainRand(args.dr_seed, strength=args.dr_strength,
                        photometric=not args.photo_aug)
        print(f"[vrl-v2] photometric/cam DR seed={args.dr_seed} strength={args.dr_strength} "
              f"photometric_cpu={not args.photo_aug}",
              flush=True)

    meta = {
        "arch": "v2", "T": 2, "H": args.height, "W": args.width,
        "state_dim": 6, "mask_ball_state": True, "action_dim": 3,
        "obs": "pixels", "hidden": 256,
        "stereo": bool(args.stereo),
        "stereo_world": bool(args.stereo_world_frame),
        "far": False if args.stereo else bool(args.far),
        "far_render": [far_h_req, far_w_req],
        "far_pool2": int(far_pool2),
        "far_every": int(far_every),
        "serve_speed": [float(v) for v in params.speed_range],
        "radius": float(params.radius) if isinstance(params.radius, (int, float)) else [float(v) for v in params.radius], "task": ev.TASK,
        "backend": str(args.backend),
    }

    camera = ev.VACam(env, args.height, args.width, bg_dr=bg_dr)
    far_cam = None
    stereo_cam = None
    band_h = band_w = 0
    sh = sw = 0
    if args.stereo:
        stereo_cam = ev.FastStereoCam(
            env, height=args.stereo_height, width=args.stereo_width, bg_dr=bg_dr)
        if stereo_cam.h % 4 != 0 or stereo_cam.w % 4 != 0:
            raise SystemExit(
                f"stereo band {stereo_cam.h}x{stereo_cam.w} must be divisible by 4")
        sh, sw = int(stereo_cam.h), int(stereo_cam.w)
        import detect as det

        meta["stereo_render"] = [int(args.stereo_height), int(args.stereo_width)]
        meta["stereo_crop"] = [int(stereo_cam.crop[0]), int(stereo_cam.crop[1])]
        meta["stereo_h"] = sh
        meta["stereo_w"] = sw
        meta["stereo_baseline"] = float(det.BASELINE)
        meta["stereo_fovy"] = float(det.FOVY)
        meta["cam_pitch_deg"] = math.degrees(float(det.CAM_PITCH))
        meta["cam_xy"] = [float(det.CAM_XY[0]), float(det.CAM_XY[1])]
        meta["grad_ckpt"] = (not args.no_grad_ckpt)
        print(f"[vrl-v2] stereo band rows {stereo_cam.crop} -> 2x{sh}x{sw} "
              f"(HL8046 {det.W}x{det.H}, baseline={det.BASELINE:.2f}m, "
              f"fovy={det.FOVY:g})", flush=True)
    elif args.far:
        far_cam = ev.FarCam(env, height=far_h_req, width=far_w_req, pool=1, bg_dr=bg_dr)
        # Ensure band height & width divide (far_pool2 * 4) for CamEncoder's 4x downsample
        div = int(far_pool2) * 4
        h_raw = far_cam.crop[1] - far_cam.crop[0]
        h_even = h_raw - (h_raw % div)
        far_cam.crop = (far_cam.crop[1] - h_even, far_cam.crop[1])
        far_cam.h = h_even
        far_cam.ph = h_even // far_cam.pool
        band_h = h_even // int(far_pool2)
        band_w = far_cam.w // int(far_pool2)
        meta["far_h"], meta["far_w"] = int(band_h), int(band_w)
        meta["far_crop"] = [int(far_cam.crop[0]), int(far_cam.crop[1])]
        print(f"[vrl-v2] far band rows {far_cam.crop} -> {band_h}x{band_w} "
              f"(every={far_every}, pool2={far_pool2})", flush=True)
    if dr is not None:
        camera.dr = dr
        if far_cam is not None:
            far_cam.dr = dr
        if stereo_cam is not None:
            stereo_cam.dr = dr

    teacher = None
    if args.bc_weight > 0.0:
        teacher = ev.TeacherSource(act_cfg)
        teacher.attach(env)

    policy = VRLPolicyV2(meta).to(device)
    if args.init is not None:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        ck_meta = ck.get("meta", {})
        src = dict(ck["model"])
        if policy.stereo and (not ck_meta.get("stereo", False)) and ck_meta.get("far", False):
            mapped = {}
            for k, v in src.items():
                if k.startswith("near_enc."):
                    mapped[k] = v
                elif k.startswith("far_enc."):
                    mapped["stereo_enc." + k[len("far_enc."):]] = v
                else:
                    mapped[k] = v
            src = mapped
        target = policy.state_dict()
        skip_in_proj = (
            "in_proj.0.weight" in src and "in_proj.0.weight" in target
            and tuple(src["in_proj.0.weight"].shape) != tuple(target["in_proj.0.weight"].shape)
        )
        filtered = {}
        skipped_shape: list[str] = []
        skipped_in_proj: list[str] = []
        skipped_unmapped: list[str] = []
        for k, v in src.items():
            if skip_in_proj and k.startswith("in_proj.0."):
                skipped_in_proj.append(k)
                continue
            if k not in target:
                skipped_unmapped.append(k)
                continue
            if tuple(v.shape) != tuple(target[k].shape):
                skipped_shape.append(k)
                continue
            filtered[k] = v
        missing, unexpected = policy.load_state_dict(filtered, strict=False)
        n_skipped = len(skipped_shape) + len(skipped_in_proj) + len(skipped_unmapped)
        print(f"[vrl-v2] init {args.init} transferred={len(filtered)} skipped={n_skipped} "
              f"(shape={skipped_shape}, in_proj.0={skipped_in_proj}, unmapped={skipped_unmapped}) "
              f"missing={len(missing)} unexpected={list(unexpected)}", flush=True)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    S, N = args.steps, args.envs
    chunk_len = min(args.chunk_len, S)
    if S % chunk_len != 0:
        raise SystemExit(f"--steps {S} must be divisible by --chunk-len {chunk_len}")
    n_chunks_time = S // chunk_len

    # Pre-allocated CPU rollout buffers (uint8 frames keep RAM ~0.9 GB)
    near_buf = np.empty((S, N, 3, args.height, args.width), dtype=np.uint8)
    near_has_prev_buf = np.empty((S, N), dtype=bool)
    far_buf = (np.empty((S, N, 3, band_h, band_w), dtype=np.uint8)
               if far_cam is not None else None)
    far_prev_step_buf = np.empty((S, N), dtype=np.int16) if far_cam is not None else None
    sl_buf = np.empty((S, N, 3, sh, sw), dtype=np.uint8) if stereo_cam is not None else None
    sr_buf = np.empty((S, N, 3, sh, sw), dtype=np.uint8) if stereo_cam is not None else None

    caught = played = 0
    stu_caught = stu_played = 0
    started = time.perf_counter()
    log = []
    h_gru = policy.init_hidden(N, device)
    obs_cur = state.obs["obs"][:, :12].detach().clone()
    near_prev_u8 = None
    far_prev_u8 = None
    sl_prev_u8 = None
    sr_prev_u8 = None
    has_prev = np.zeros(N, dtype=bool)
    done_prev_step = np.ones(N, dtype=bool)
    use_teacher = np.zeros(N, dtype=bool)
    entered_p2 = False
    p2_hist = collections.deque(maxlen=20)
    best_p2_rate = -1.0

    for it in range(args.iters):
        if time.perf_counter() - started > args.timebox:
            print(f"[vrl-v2] timebox {args.timebox:.0f}s at iteration {it}", flush=True)
            break
        is_p1 = (it < args.bc_warmup_iters) and (teacher is not None)
        if not is_p1 and not entered_p2 and args.bc_warmup_iters > 0:
            entered_p2 = True
            for g in opt.param_groups:
                g["lr"] = args.ppo_lr
            print(f"[vrl-v2] entering Phase 2 (PPO+BC) at iter {it}, lr={args.ppo_lr}", flush=True)
        if is_p1:
            beta = args.dagger_beta_init * max(
                0.0, 1.0 - it / max(1.0, 0.7 * args.bc_warmup_iters))
            use_teacher = (np.random.rand(N) < beta)
        else:
            beta = 0.0
            use_teacher[:] = False
        if bg_dr is not None:
            bg_dr.resample()
            has_prev[:] = False  # never diff across a background resample
        if dr is not None:
            dr.resample()
            has_prev[:] = False

        prev_stu_caught = stu_caught
        prev_stu_played = stu_played
        t0 = time.perf_counter()
        privs = torch.empty((S, N, 12), device=device, dtype=torch.float32)
        actions = torch.empty((S, N, 3), device=device, dtype=torch.float32)
        logps = torch.empty((S, N), device=device, dtype=torch.float32)
        values = torch.empty((S, N), device=device, dtype=torch.float32)
        rewards = torch.empty((S, N), device=device, dtype=torch.float32)
        dones = torch.empty((S, N), device=device, dtype=torch.float32)
        done_prevs = torch.empty((S, N), device=device, dtype=torch.float32)
        priors = torch.empty((S, N, 3), device=device, dtype=torch.float32) if teacher is not None else None
        term_ws = torch.empty((S, N), device=device, dtype=torch.float32) if teacher is not None else None

        near_u_gt = torch.empty((S, N), device=device, dtype=torch.float32)
        near_v_gt = torch.empty((S, N), device=device, dtype=torch.float32)
        near_vis_gt = torch.empty((S, N), device=device, dtype=torch.float32)
        near_ign = torch.empty((S, N), device=device, dtype=torch.bool)
        far_u_gt = torch.empty((S, N), device=device, dtype=torch.float32) if far_cam is not None else None
        far_v_gt = torch.empty((S, N), device=device, dtype=torch.float32) if far_cam is not None else None
        far_vis_gt = torch.empty((S, N), device=device, dtype=torch.float32) if far_cam is not None else None
        sl_u_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None
        sl_v_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None
        sl_vis_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None
        sr_u_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None
        sr_v_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None
        sr_vis_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None
        st_s_gt = torch.empty((S, N), device=device, dtype=torch.float32) if stereo_cam is not None else None

        h_chunk_inits = torch.empty((n_chunks_time, 1, N, policy.gru_dim),
                                    device=device, dtype=torch.float32)
        last_far_step = np.full(N, -1, dtype=np.int16)
        last_far_u8 = None

        policy.eval()
        diag_clamp = []
        for step in range(S):
            if step % chunk_len == 0:
                h_chunk_inits[step // chunk_len] = h_gru
            done_prevs[step] = torch.as_tensor(done_prev_step, device=device, dtype=torch.float32)

            snap = np.asarray(env.get_physics_state_snapshot())
            near_hwc = camera.render(snap)
            near_chw = np.ascontiguousarray(near_hwc.transpose(0, 3, 1, 2))
            near_buf[step] = near_chw
            near_has_prev_buf[step] = has_prev

            if near_prev_u8 is None:
                near_prev_u8 = near_chw.copy()
            hp_t = torch.as_tensor(has_prev, device=device)[:, None, None, None]
            cur_n_f = torch.from_numpy(near_chw).to(device).float().div_(255.0)
            prev_n_f = torch.where(hp_t, torch.from_numpy(near_prev_u8).to(device).float().div_(255.0), cur_n_f)
            near_6 = torch.cat([cur_n_f - 0.5, cur_n_f - prev_n_f], dim=1)
            near_prev_u8 = near_chw

            bpos_w = met._ball(env)[0].detach().cpu().numpy()
            un, vn, visn, sn = _project_targets(camera, bpos_w, args.height, args.width,
                                                min_depth=0.25, max_depth=16.0)
            near_u_gt[step] = torch.as_tensor(un, device=device)
            near_v_gt[step] = torch.as_tensor(vn, device=device)
            near_vis_gt[step] = torch.as_tensor(visn, device=device)
            near_ign[step] = torch.as_tensor((sn >= 16.0) & (sn < 28.0), device=device)

            aux_6 = None
            if stereo_cam is not None:
                band_l, band_r = stereo_cam.render(snap)
                sl_chw = np.ascontiguousarray(band_l.transpose(0, 3, 1, 2))
                sr_chw = np.ascontiguousarray(band_r.transpose(0, 3, 1, 2))
                sl_buf[step] = sl_chw
                sr_buf[step] = sr_chw
                if sl_prev_u8 is None:
                    sl_prev_u8 = sl_chw.copy()
                if sr_prev_u8 is None:
                    sr_prev_u8 = sr_chw.copy()
                cur_sl_f = torch.from_numpy(sl_chw).to(device).float().div_(255.0)
                cur_sr_f = torch.from_numpy(sr_chw).to(device).float().div_(255.0)
                prev_sl_f = torch.where(hp_t, torch.from_numpy(sl_prev_u8).to(device).float().div_(255.0), cur_sl_f)
                prev_sr_f = torch.where(hp_t, torch.from_numpy(sr_prev_u8).to(device).float().div_(255.0), cur_sr_f)
                sl_6 = torch.cat([cur_sl_f - 0.5, cur_sl_f - prev_sl_f], dim=1)
                sr_6 = torch.cat([cur_sr_f - 0.5, cur_sr_f - prev_sr_f], dim=1)
                sl_prev_u8 = sl_chw
                sr_prev_u8 = sr_chw
                aux_6 = (sl_6, sr_6)
                (ul, vl, sl_d), (ur, vr, sr_d) = stereo_cam.project_world(bpos_w)
                in_l = (sl_d > 0.5) & (sl_d < 35.0) & (ul >= 0.0) & (ul < sw) & (vl >= 0.0) & (vl < sh)
                in_r = (sr_d > 0.5) & (sr_d < 35.0) & (ur >= 0.0) & (ur < sw) & (vr >= 0.0) & (vr < sh)
                sl_u_gt[step] = torch.as_tensor(np.where(in_l, (ul + 0.5) * (2.0 / sw) - 1.0, 0.0).astype(np.float32), device=device)
                sl_v_gt[step] = torch.as_tensor(np.where(in_l, (vl + 0.5) * (2.0 / sh) - 1.0, 0.0).astype(np.float32), device=device)
                sl_vis_gt[step] = torch.as_tensor(in_l.astype(np.float32), device=device)
                sr_u_gt[step] = torch.as_tensor(np.where(in_r, (ur + 0.5) * (2.0 / sw) - 1.0, 0.0).astype(np.float32), device=device)
                sr_v_gt[step] = torch.as_tensor(np.where(in_r, (vr + 0.5) * (2.0 / sh) - 1.0, 0.0).astype(np.float32), device=device)
                sr_vis_gt[step] = torch.as_tensor(in_r.astype(np.float32), device=device)
                st_s_gt[step] = torch.as_tensor((0.5 * (sl_d + sr_d)).astype(np.float32), device=device)
            elif far_cam is not None:
                need_far = (last_far_u8 is None) or (far_every <= 1) or (step % far_every == 0) or (last_far_step < 0).any()
                if need_far:
                    band = far_cam.render(snap)
                    if far_pool2 > 1:
                        band = band.reshape(N, band_h, far_pool2, band_w, far_pool2, 3).max(axis=(2, 4))
                    far_chw = np.ascontiguousarray(band.transpose(0, 3, 1, 2))
                    far_buf[step] = far_chw
                    far_prev_step_buf[step] = np.where(has_prev & (last_far_step >= 0), last_far_step, -1)
                    if far_prev_u8 is None:
                        far_prev_u8 = far_chw.copy()
                    cur_f_f = torch.from_numpy(far_chw).to(device).float().div_(255.0)
                    prev_f_mask = torch.as_tensor(has_prev & (last_far_step >= 0), device=device)[:, None, None, None]
                    prev_f_f = torch.where(prev_f_mask, torch.from_numpy(far_prev_u8).to(device).float().div_(255.0), cur_f_f)
                    far_6 = torch.cat([cur_f_f - 0.5, cur_f_f - prev_f_f], dim=1)
                    far_prev_u8 = far_chw
                    last_far_u8 = far_6
                    last_far_step[:] = step
                    uf, vf, visf, _ = _project_targets(far_cam, bpos_w, band_h, band_w,
                                                       min_depth=0.5, max_depth=35.0)
                    far_u_gt[step] = torch.as_tensor(uf, device=device)
                    far_v_gt[step] = torch.as_tensor(vf, device=device)
                    far_vis_gt[step] = torch.as_tensor(visf, device=device)
                else:
                    far_buf[step] = far_buf[step - 1]
                    far_prev_step_buf[step] = far_prev_step_buf[step - 1]
                    far_6 = last_far_u8
                    far_u_gt[step] = far_u_gt[step - 1]
                    far_v_gt[step] = far_v_gt[step - 1]
                    far_vis_gt[step] = far_vis_gt[step - 1]
                aux_6 = far_6

            priv_12 = obs_cur.to(device, torch.float32)
            with torch.no_grad():
                dist, value, h_gru = policy.step_dist_value(near_6, aux_6, priv_12, h_gru)
                raw = dist.sample()
                action = raw.clamp(-1.0, 1.0)
                diag_clamp.append(float((action != raw).float().mean().item()))
                exec_action = action
                if teacher is not None:
                    prior = teacher.act(env, state, np.ones(N, dtype=bool), None, None)
                    if args.terminal_time > 0:
                        t_rem = np.where(~teacher.goal_valid, np.inf,
                                         teacher.goal_t - teacher.age)
                        t_rem_t = torch.as_tensor(t_rem, device=device, dtype=torch.float32)
                        w_bc = 1.0 + (args.terminal_bc_mult - 1.0) * torch.clamp(
                            1.0 - t_rem_t / args.terminal_time, 0.0, 1.0)
                    else:
                        d_ball = 5.0 * priv_12[:, 6:8].norm(dim=-1)
                        w_bc = 1.0 + (args.terminal_bc_mult - 1.0) * torch.clamp(
                            1.0 - d_ball / args.terminal_dist, 0.0, 1.0)
                    if is_p1 and use_teacher.any():
                        ut_t = torch.as_tensor(use_teacher, device=device, dtype=torch.bool).unsqueeze(-1)
                        exec_action = torch.where(ut_t, prior.to(device), action)
                logp = dist.log_prob(exec_action).sum(-1)

            state = env.step(exec_action.detach().to(env.device))
            reward = state.reward.detach().to(device=device, dtype=torch.float32)
            done = (state.terminated | state.truncated).detach().to(device=device, dtype=torch.float32)
            got = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
            ended = done.detach().cpu().numpy().astype(bool)
            for row in np.flatnonzero(ended):
                played += 1
                caught += int(got[row])
                if not use_teacher[row]:
                    stu_played += 1
                    stu_caught += int(got[row])

            privs[step] = priv_12
            actions[step] = exec_action.detach()
            logps[step] = logp.detach()
            values[step] = value.detach()
            rewards[step] = reward
            dones[step] = done
            if teacher is not None:
                priors[step] = prior.detach().to(device=device, dtype=torch.float32)
                term_ws[step] = w_bc.detach().to(device=device, dtype=torch.float32)

            obs_next = state.obs["obs"][:, :12].detach().clone()
            if teacher is not None:
                teacher.after_step(ended)
            has_prev[:] = True
            done_prev_step[:] = ended
            ids = np.flatnonzero(ended)
            if ids.size:
                reset_obs, _info = env.reset(torch.as_tensor(ids, dtype=torch.int64, device=env.device))
                fresh = reset_obs["obs"] if isinstance(reset_obs, dict) else reset_obs
                fresh = torch.as_tensor(fresh).detach()
                if fresh.shape[0] == len(ids):
                    obs_next[torch.as_tensor(ids, device=obs_next.device)] = fresh[:, :12]
                else:
                    obs_next[torch.as_tensor(ids, device=obs_next.device)] = \
                        fresh[torch.as_tensor(ids, device=fresh.device), :12]
                ended_t = torch.as_tensor(ended, device=device, dtype=torch.bool)
                h_gru[:, ended_t, :] = 0.0
                has_prev[ids] = False
                last_far_step[ids] = -1
                if is_p1:
                    use_teacher[ids] = (np.random.rand(ids.size) < beta)
                else:
                    use_teacher[ids] = False
            obs_cur = obs_next

        # Bootstrap last value
        with torch.no_grad():
            snap = np.asarray(env.get_physics_state_snapshot())
            near_last = np.ascontiguousarray(camera.render(snap).transpose(0, 3, 1, 2))
            cur_n_f = torch.from_numpy(near_last).to(device).float().div_(255.0)
            hp_t = torch.as_tensor(has_prev, device=device)[:, None, None, None]
            prev_n_f = torch.where(hp_t, torch.from_numpy(near_prev_u8).to(device).float().div_(255.0), cur_n_f)
            near_6_last = torch.cat([cur_n_f - 0.5, cur_n_f - prev_n_f], dim=1)
            aux_6_last = None
            if stereo_cam is not None:
                band_l, band_r = stereo_cam.render(snap)
                sl_last = np.ascontiguousarray(band_l.transpose(0, 3, 1, 2))
                sr_last = np.ascontiguousarray(band_r.transpose(0, 3, 1, 2))
                cur_sl_f = torch.from_numpy(sl_last).to(device).float().div_(255.0)
                cur_sr_f = torch.from_numpy(sr_last).to(device).float().div_(255.0)
                prev_sl_f = torch.where(hp_t, torch.from_numpy(sl_prev_u8).to(device).float().div_(255.0), cur_sl_f)
                prev_sr_f = torch.where(hp_t, torch.from_numpy(sr_prev_u8).to(device).float().div_(255.0), cur_sr_f)
                aux_6_last = (
                    torch.cat([cur_sl_f - 0.5, cur_sl_f - prev_sl_f], dim=1),
                    torch.cat([cur_sr_f - 0.5, cur_sr_f - prev_sr_f], dim=1),
                )
            elif far_cam is not None:
                band = far_cam.render(snap)
                if far_pool2 > 1:
                    band = band.reshape(N, band_h, far_pool2, band_w, far_pool2, 3).max(axis=(2, 4))
                far_last = np.ascontiguousarray(band.transpose(0, 3, 1, 2))
                cur_f_f = torch.from_numpy(far_last).to(device).float().div_(255.0)
                prev_f_mask = torch.as_tensor(has_prev & (last_far_step >= 0), device=device)[:, None, None, None]
                prev_f_f = torch.where(prev_f_mask, torch.from_numpy(far_prev_u8).to(device).float().div_(255.0), cur_f_f)
                aux_6_last = torch.cat([cur_f_f - 0.5, cur_f_f - prev_f_f], dim=1)
            _, last_value, _ = policy.step_dist_value(near_6_last, aux_6_last, obs_cur.to(device, torch.float32), h_gru)

        adv, ret = compute_gae(rewards, torch.cat([values, last_value[None]]), dones, args.gamma, args.lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Recurrent PPO update over (time_chunk x env_slice) minibatches
        policy.train()
        chunk_envs = min(args.chunk_envs, N)
        env_groups = [np.arange(i, min(i + chunk_envs, N)) for i in range(0, N, chunk_envs)]
        chunks = [(tc, eg) for tc in range(n_chunks_time) for eg in env_groups]

        diag_near_err, diag_far_err = [], []
        diag_far_pos, diag_far_neg, diag_b3d = [], [], []
        diag_sl_err, diag_sr_err, diag_st_m = [], [], []
        all_kls = []
        stats = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        pg_weight = 0.0 if is_p1 else 1.0
        bc_mult = 1.0 if is_p1 else args.bc_p2_mult
        grad_accum = max(1, int(args.grad_accum))
        for _epoch in range(args.epochs):
            perm = np.random.permutation(len(chunks))
            epoch_kls = []
            for g0 in range(0, len(perm), grad_accum):
                group = perm[g0:g0 + grad_accum]
                opt.zero_grad(set_to_none=True)
                g_scale = 1.0 / len(group)
                for ci in group:
                    tc, eg = chunks[ci]
                    t0_c, t1_c = tc * chunk_len, (tc + 1) * chunk_len
                    eg_t = torch.as_tensor(eg, device=device, dtype=torch.long)

                    # Build (chunk_len, B_e, 6, H, W) on GPU with 1-shot H2D transfers
                    cur_n = torch.from_numpy(np.ascontiguousarray(near_buf[t0_c:t1_c, eg])).to(device).float().div_(255.0)
                    hp_chunk = torch.as_tensor(near_has_prev_buf[t0_c:t1_c, eg], device=device)[:, :, None, None, None]
                    if t0_c == 0:
                        if chunk_len > 1:
                            p_tail = torch.from_numpy(np.ascontiguousarray(near_buf[0:t1_c - 1, eg])).to(device).float().div_(255.0)
                            prev_raw = torch.cat([cur_n[0:1], p_tail], dim=0)
                        else:
                            prev_raw = cur_n
                    else:
                        prev_raw = torch.from_numpy(np.ascontiguousarray(near_buf[t0_c - 1:t1_c - 1, eg])).to(device).float().div_(255.0)
                    prev_n = torch.where(hp_chunk, prev_raw, cur_n)
                    near_seq = torch.cat([cur_n - 0.5, cur_n - prev_n], dim=2)
                    del cur_n, prev_raw, prev_n
                    # No update-time photometric augmentation: logp_old was computed on
                    # clean rollout frames, so augmenting here would make the importance
                    # ratio and KL reflect an image mismatch instead of policy drift.

                    aux_seq = None
                    if stereo_cam is not None:
                        cur_sl = torch.from_numpy(np.ascontiguousarray(sl_buf[t0_c:t1_c, eg])).to(device).float().div_(255.0)
                        cur_sr = torch.from_numpy(np.ascontiguousarray(sr_buf[t0_c:t1_c, eg])).to(device).float().div_(255.0)
                        if t0_c == 0:
                            if chunk_len > 1:
                                psl_tail = torch.from_numpy(np.ascontiguousarray(sl_buf[0:t1_c - 1, eg])).to(device).float().div_(255.0)
                                psr_tail = torch.from_numpy(np.ascontiguousarray(sr_buf[0:t1_c - 1, eg])).to(device).float().div_(255.0)
                                prev_sl_raw = torch.cat([cur_sl[0:1], psl_tail], dim=0)
                                prev_sr_raw = torch.cat([cur_sr[0:1], psr_tail], dim=0)
                                del psl_tail, psr_tail
                            else:
                                prev_sl_raw = cur_sl
                                prev_sr_raw = cur_sr
                        else:
                            prev_sl_raw = torch.from_numpy(np.ascontiguousarray(sl_buf[t0_c - 1:t1_c - 1, eg])).to(device).float().div_(255.0)
                            prev_sr_raw = torch.from_numpy(np.ascontiguousarray(sr_buf[t0_c - 1:t1_c - 1, eg])).to(device).float().div_(255.0)
                        prev_sl = torch.where(hp_chunk, prev_sl_raw, cur_sl)
                        prev_sr = torch.where(hp_chunk, prev_sr_raw, cur_sr)
                        sl_seq = torch.cat([cur_sl - 0.5, cur_sl - prev_sl], dim=2)
                        sr_seq = torch.cat([cur_sr - 0.5, cur_sr - prev_sr], dim=2)
                        del cur_sl, cur_sr, prev_sl_raw, prev_sr_raw, prev_sl, prev_sr
                        aux_seq = (sl_seq, sr_seq)
                        del sl_seq, sr_seq
                    elif far_cam is not None:
                        cur_f = torch.from_numpy(np.ascontiguousarray(far_buf[t0_c:t1_c, eg])).to(device).float().div_(255.0)
                        if far_every <= 1:
                            if t0_c == 0:
                                if chunk_len > 1:
                                    pf_tail = torch.from_numpy(np.ascontiguousarray(far_buf[0:t1_c - 1, eg])).to(device).float().div_(255.0)
                                    prev_f_raw = torch.cat([cur_f[0:1], pf_tail], dim=0)
                                else:
                                    prev_f_raw = cur_f
                            else:
                                prev_f_raw = torch.from_numpy(np.ascontiguousarray(far_buf[t0_c - 1:t1_c - 1, eg])).to(device).float().div_(255.0)
                            f_hp = torch.as_tensor(far_prev_step_buf[t0_c:t1_c, eg] >= 0, device=device)[:, :, None, None, None]
                            prev_f = torch.where(f_hp, prev_f_raw, cur_f)
                        else:
                            prev_f = torch.empty_like(cur_f)
                            for k_t, t_abs in enumerate(range(t0_c, t1_c)):
                                p_idx = far_prev_step_buf[t_abs, eg]
                                valid_p = p_idx >= 0
                                if not valid_p.any():
                                    prev_f[k_t] = cur_f[k_t]
                                else:
                                    safe_idx = np.where(valid_p, p_idx, t_abs)
                                    p_t = torch.from_numpy(np.ascontiguousarray(far_buf[safe_idx, eg])).to(device).float().div_(255.0)
                                    vm = torch.as_tensor(valid_p, device=device)[:, None, None, None]
                                    prev_f[k_t] = torch.where(vm, p_t, cur_f[k_t])
                        far_seq = torch.cat([cur_f - 0.5, cur_f - prev_f], dim=2)
                        aux_seq = far_seq

                    priv_seq = privs[t0_c:t1_c][:, eg_t]
                    prop_seq = priv_seq[..., :6]
                    dp_seq = done_prevs[t0_c:t1_c][:, eg_t]
                    h0 = h_chunk_inits[tc][:, eg_t].detach()

                    dist, val_seq, aux = policy.eval_sequence(
                        near_seq, aux_seq, prop_seq, priv_seq, dp_seq, h0)

                    act_seq = actions[t0_c:t1_c][:, eg_t]
                    logp_old = logps[t0_c:t1_c][:, eg_t]
                    adv_seq = adv[t0_c:t1_c][:, eg_t]
                    ret_seq = ret[t0_c:t1_c][:, eg_t]

                    logp_new = dist.log_prob(act_seq).sum(-1)
                    log_ratio = (logp_new - logp_old).clamp(-5.0, 5.0)
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        epoch_kls.append(float(approx_kl.item()))
                    pg = -torch.min(ratio * adv_seq,
                                    ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * adv_seq).mean()
                    vloss = F.mse_loss(val_seq, ret_seq)
                    ent = dist.entropy().sum(-1).mean()
                    loss = pg_weight * pg + 0.5 * vloss - (0.0 if is_p1 else args.entropy * ent)

                    bc = torch.zeros((), device=device)
                    if priors is not None:
                        prior_seq = priors[t0_c:t1_c][:, eg_t]
                        w_seq = term_ws[t0_c:t1_c][:, eg_t]
                        bc = ((dist.mean - prior_seq).square().mean(-1) * w_seq).mean()
                        loss = loss + (bc_mult * args.bc_weight) * bc

                    b3d_loss = torch.zeros((), device=device)
                    if args.ball3d_weight > 0.0:
                        b3d_loss = F.smooth_l1_loss(aux["ball3d"], priv_seq[..., 6:12], beta=0.1)
                        loss = loss + args.ball3d_weight * b3d_loss
                        with torch.no_grad():
                            err_m = 5.0 * (aux["ball3d"][..., :3] - priv_seq[..., 6:9]).norm(dim=-1)
                            diag_b3d.append(err_m.median().item())

                    aux_loss = torch.zeros((), device=device)
                    if args.aux_weight > 0.0:
                        nu = near_u_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                        nv = near_v_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                        nvis = near_vis_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                        nign = near_ign[t0_c:t1_c][:, eg_t].reshape(-1)
                        aux_near = heatmap_loc_loss(
                            aux["near_heat"], aux["near_u"], aux["near_v"], nu, nv, nvis, ignore_mask=nign)
                        aux_loss = aux_loss + aux_near
                        with torch.no_grad():
                            vm = (nvis > 0.5) & (~nign)
                            if vm.any():
                                du = (aux["near_u"][vm] - nu[vm]) * (args.width * 0.5)
                                dv = (aux["near_v"][vm] - nv[vm]) * (args.height * 0.5)
                                diag_near_err.append(torch.hypot(du, dv).median().item())

                        if stereo_cam is not None:
                            slu = sl_u_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            slv = sl_v_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            slvis = sl_vis_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            sru = sr_u_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            srv = sr_v_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            srvis = sr_vis_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            aux_sl = heatmap_loc_loss(
                                aux["sl_heat"], aux["sl_u"], aux["sl_v"], slu, slv, slvis)
                            aux_sr = heatmap_loc_loss(
                                aux["sr_heat"], aux["sr_u"], aux["sr_v"], sru, srv, srvis)
                            aux_loss = aux_loss + 0.5 * (aux_sl + aux_sr)
                            with torch.no_grad():
                                lvm = slvis > 0.5
                                if lvm.any():
                                    du = (aux["sl_u"][lvm] - slu[lvm]) * (sw * 0.5)
                                    dv = (aux["sl_v"][lvm] - slv[lvm]) * (sh * 0.5)
                                    diag_sl_err.append(torch.hypot(du, dv).median().item())
                                    diag_far_pos.append(aux["sl_vis"][lvm].mean().item())
                                lnm = slvis < 0.5
                                if lnm.any():
                                    diag_far_neg.append(aux["sl_vis"][lnm].mean().item())
                                rvm = srvis > 0.5
                                if rvm.any():
                                    du = (aux["sr_u"][rvm] - sru[rvm]) * (sw * 0.5)
                                    dv = (aux["sr_v"][rvm] - srv[rvm]) * (sh * 0.5)
                                    diag_sr_err.append(torch.hypot(du, dv).median().item())
                                svm = (slvis > 0.5) & (srvis > 0.5)
                                if svm.any():
                                    st_gt_flat = st_s_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                                    diag_st_m.append(
                                        (aux["stereo_depth_m"][svm] - st_gt_flat[svm]).abs().median().item())
                        elif far_cam is not None:
                            fu = far_u_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            fv = far_v_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            fvis = far_vis_gt[t0_c:t1_c][:, eg_t].reshape(-1)
                            aux_far = heatmap_loc_loss(
                                aux["far_heat"], aux["far_u"], aux["far_v"], fu, fv, fvis)
                            aux_loss = aux_loss + aux_far
                            with torch.no_grad():
                                fvm = fvis > 0.5
                                if fvm.any():
                                    du = (aux["far_u"][fvm] - fu[fvm]) * (band_w * 0.5)
                                    dv = (aux["far_v"][fvm] - fv[fvm]) * (band_h * 0.5)
                                    diag_far_err.append(torch.hypot(du, dv).median().item())
                                    diag_far_pos.append(aux["far_vis"][fvm].mean().item())
                                fnm = fvis < 0.5
                                if fnm.any():
                                    diag_far_neg.append(aux["far_vis"][fnm].mean().item())
                        loss = loss + args.aux_weight * aux_loss

                    del near_seq, aux_seq, dist, val_seq, aux
                    (loss * g_scale).backward()
                    stats = (float(pg.detach()), float(vloss.detach()), float(ent.detach()),
                             float(bc.detach()), float(aux_loss.detach()), float(b3d_loss.detach()))
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                if is_p1:
                    policy.log_std.data.clamp_(-2.5, -1.5)
            all_kls.extend(epoch_kls)
            mean_epoch_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
            if (not is_p1) and args.target_kl > 0.0 and mean_epoch_kl > 1.5 * args.target_kl:
                break

        dt = time.perf_counter() - t0
        if not is_p1:
            p2_hist.append((stu_caught - prev_stu_caught, stu_played - prev_stu_played))
            if sum(d[1] for d in p2_hist) >= 50:
                rolling_rate = sum(d[0] for d in p2_hist) / sum(d[1] for d in p2_hist)
                if rolling_rate > best_p2_rate:
                    best_p2_rate = rolling_rate
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": policy.state_dict(), "meta": meta},
                               args.out.with_name(f"{args.out.stem}_best{args.out.suffix}"))
        rate = 100.0 * caught / max(played, 1)
        stu_rate = 100.0 * stu_caught / max(stu_played, 1)
        n_px = float(np.median(diag_near_err)) if diag_near_err else float("nan")
        f_px = float(np.median(diag_far_err)) if diag_far_err else float("nan")
        f_vp = float(np.mean(diag_far_pos)) if diag_far_pos else float("nan")
        f_vn = float(np.mean(diag_far_neg)) if diag_far_neg else float("nan")
        b3d_m = float(np.median(diag_b3d)) if diag_b3d else float("nan")
        mean_kl = float(np.mean(all_kls)) if all_kls else 0.0
        clamp_frac = float(np.mean(diag_clamp)) if diag_clamp else float('nan')
        sl_px = float(np.median(diag_sl_err)) if diag_sl_err else float("nan")
        sr_px = float(np.median(diag_sr_err)) if diag_sr_err else float("nan")
        st_m = float(np.median(diag_st_m)) if diag_st_m else float("nan")
        phase_tag = "P1" if is_p1 else "P2"
        rec = {
            "iter": it, "phase": phase_tag, "caught": caught, "played": played, "rate": rate,
            "stu_caught": stu_caught, "stu_played": stu_played, "stu_rate": stu_rate,
            "seconds": round(dt, 1), "pg": stats[0], "vloss": stats[1],
            "entropy": stats[2], "bc": stats[3], "aux": stats[4], "b3d_m": b3d_m,
            "kl": mean_kl, "clamp_frac": clamp_frac,
            "near_px": n_px, "far_px": f_px, "far_vis_pos": f_vp, "far_vis_neg": f_vn,
        }
        if stereo_cam is not None:
            rec.update({"sl_px": sl_px, "sr_px": sr_px, "st_m": st_m})
        log.append(rec)
        if (it + 1) % 5 == 0 or it == 0:
            px_str = (f"px(n={n_px:.1f},sl={sl_px:.1f},sr={sr_px:.1f}) st {st_m:.2f}m"
                      if stereo_cam is not None
                      else f"px(n={n_px:.1f},f={f_px:.1f})")
            print(f"[vrl-v2 {it:03d} {phase_tag}] stu {stu_caught}/{stu_played}={stu_rate:.1f}% "
                  f"(all {caught}/{played}={rate:.1f}%)  rew {rewards.mean().item():+.4f}  "
                  f"pg {stats[0]:+.4f} kl {mean_kl:.4f} bc {stats[3]:.4f} aux {stats[4]:.2f} "
                  f"b3d {b3d_m:.2f}m  {px_str} vis(+{f_vp:.2f}/-{f_vn:.2f}) "
                  f"ent {stats[2]:.2f} clamp {clamp_frac:.3f}  {dt:.1f}s", flush=True)
        if (it + 1) % 10 == 0 or it == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": policy.state_dict(), "meta": meta}, args.out)
        if args.save_every > 0 and (it + 1) % args.save_every == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": policy.state_dict(), "meta": meta},
                args.out.with_name(
                    f"{args.out.stem}_iter{it + 1:04d}{args.out.suffix}"))

    dt = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "meta": meta}, args.out)
    summary = {"arch": "v2", "envs": args.envs, "steps": args.steps, "iters": len(log),
               "episodes": played, "caught": caught,
               "catch_rate": caught / max(played, 1), "wall_s": round(dt, 1),
               "obs": args.obs, "bc_weight": args.bc_weight, "aux_weight": args.aux_weight,
               "radius": args.radius, "serve_speed": list(params.speed_range), "history": log}
    (args.out.parent / "metrics.json").write_text(json.dumps(summary, indent=1))
    print("[vrl-v2] " + json.dumps({k: summary[k] for k in
                                     ("episodes", "caught", "catch_rate", "wall_s")}), flush=True)
    if stereo_cam is not None:
        stereo_cam.close()
    if far_cam is not None:
        far_cam.close()
    camera.close()
    env.close()


def _train_v1(args, ev) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    cfg, override, params, act_cfg = ev.build_cfg(
        args.seed, args.radius, args.serve_speed, phys_dr=args.dr_phys,
        phys_seed=args.dr_seed, phys_strength=args.dr_phys_strength,
        backend=args.backend)
    env, state = ev.make_env(cfg, override, args.envs)
    if args.dr_phys:
        print(f"[vrl] physics DR seed={args.dr_seed} "
              f"strength={args.dr_phys_strength}", flush=True)
    meta = {
        "arch": "v1",
        "T": args.T, "H": args.height, "W": args.width, "state_dim": 12,
        "action_dim": 3, "obs": args.obs, "stem": STEM_POOL, "hidden": 256,
        "far": bool(args.far and args.obs == "pixels"),
        "far_render": [args.far_height, args.far_width], "far_pool2": args.far_pool2,
        "serve_speed": [float(v) for v in params.speed_range],
        "radius": float(params.radius), "task": ev.TASK,
        "backend": str(args.backend),
    }
    dr = None
    if args.dr:
        from dr import DomainRand

        dr = DomainRand(args.dr_seed, strength=args.dr_strength)
        print(f"[vrl] domain randomisation seed={args.dr_seed} "
              f"strength={args.dr_strength}", flush=True)

    def make_cams(dev_env):
        cam = ev.VACam(dev_env, args.height, args.width) if args.obs == "pixels" else None
        far = None
        band = (0, 0)
        if meta["far"]:
            far = ev.FarCam(dev_env, height=args.far_height, width=args.far_width, pool=1)
            h_raw = far.crop[1] - far.crop[0]
            h_even = h_raw - h_raw % args.far_pool2
            far.crop = (far.crop[1] - h_even, far.crop[1])
            far.h = h_even
            far.ph = h_even // far.pool
            band = (h_even // args.far_pool2, far.w // args.far_pool2)
            meta["far_h"], meta["far_w"] = int(band[0]), int(band[1])
            meta["far_crop"] = [int(far.crop[0]), int(far.crop[1])]
        if dr is not None:
            if cam is not None:
                cam.dr = dr
            if far is not None:
                far.dr = dr
        return cam, far, band

    camera, far_cam, (band_h, band_w) = make_cams(env)
    ring = (ev.FrameRing(args.envs, args.T, args.height, args.width)
            if camera is not None else None)
    if far_cam is not None:
        print(f"[vrl] far band rows {far_cam.crop} -> {band_h}x{band_w} "
              f"(ball {1559*0.067/20:.1f}px @20m before the {args.far_pool2}x pool)",
              flush=True)
    teacher = None
    if args.bc_weight > 0.0:
        teacher = ev.TeacherSource(act_cfg)
        teacher.attach(env)
    policy = VRLPolicy(meta).to(device)
    if args.init is not None:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = policy.load_state_dict(ck["model"], strict=False)
        print(f"[vrl] init {args.init} missing={list(missing)} "
              f"unexpected={list(unexpected)}", flush=True)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    scene_rand = None
    scene_cycle = 0
    if args.scene_dr:
        from dr_scene import SceneRand

        scene_rand = SceneRand(args.scene_seed)

    def load_scene(cycle):
        nonlocal env, state, camera, ring, far_cam, band_h, band_w
        nonlocal cfg, override, params, act_cfg
        variant = scene_rand.variant(cycle)
        if far_cam is not None:
            far_cam.close()
        if camera is not None:
            camera.close()
        env.close()
        cfg, override, params, act_cfg = ev.build_cfg(
            args.seed, args.radius, args.serve_speed, phys_dr=args.dr_phys,
            phys_seed=args.dr_seed, phys_strength=args.dr_phys_strength,
            scene_file=variant["path"], backend=args.backend)
        env, state = ev.make_env(cfg, override, args.envs)
        camera, far_cam, (band_h, band_w) = make_cams(env)
        ring = (ev.FrameRing(args.envs, args.T, args.height, args.width)
                if camera is not None else None)
        if teacher is not None:
            teacher.attach(env)
        print(f"[vrl] scene cycle {cycle}: {variant['desc']}", flush=True)

    caught = played = 0
    started = time.perf_counter()
    log = []
    for it in range(args.iters):
        if time.perf_counter() - started > args.timebox:
            print(f"[vrl] timebox {args.timebox:.0f}s at iteration {it}", flush=True)
            break
        if scene_rand is not None and it % args.scene_dr_every == 0:
            load_scene(scene_cycle)
            scene_cycle += 1
        if dr is not None:
            dr.resample()
        frames, propris, actions, logps, values, rewards, dones, priors = \
            [], [], [], [], [], [], [], []
        terminal_w = []
        fars = []
        t0 = time.perf_counter()
        obs_cur = state.obs["obs"][:, :12].detach().clone()
        far_cache = None
        for step in range(args.steps):
            if camera is not None:
                snap = np.asarray(env.get_physics_state_snapshot())
                ring.push(camera.render(snap))
                obs = prepool(ring.window().to(device), STEM_POOL)
                if far_cam is not None:
                    if step % max(1, args.far_every) == 0 or far_cache is None:
                        band = far_cam.render(snap)
                        if args.far_pool2 > 1:
                            band = band.reshape(band.shape[0], band_h, args.far_pool2,
                                                band_w, args.far_pool2, 3).max(axis=(2, 4))
                        far_cache = torch.from_numpy(np.ascontiguousarray(
                            band.transpose(0, 3, 1, 2)))
                    far_u8 = far_cache
            else:
                obs = obs_cur[:, 6:12].to(device, torch.float32)
            prop = obs_cur.to(device, torch.float32)
            far_t = (far_u8.to(device).float().div_(255.0)
                     if far_cam is not None else None)
            with torch.no_grad():
                dist, value = policy.distribution(obs, prop, far_t)
                action = dist.sample().clamp(-1.0, 1.0)
                logp = dist.log_prob(action).sum(-1)
                if teacher is not None:
                    prior = teacher.act(env, state, np.ones(args.envs, dtype=bool),
                                        None, None)
                    d_ball = 5.0 * prop[:, 6:8].norm(dim=-1)
                    w_bc = 1.0 + (args.terminal_bc_mult - 1.0) * torch.clamp(
                        1.0 - d_ball / args.terminal_dist, 0.0, 1.0)
            state = env.step(action.detach().to(env.device))
            reward = state.reward.detach().to(device=device, dtype=torch.float32)
            done = ((state.terminated | state.truncated).detach()
                    .to(device=device, dtype=torch.float32))
            got = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
            ended = done.detach().cpu().numpy().astype(bool)
            for row in np.flatnonzero(ended):
                played += 1
                caught += int(got[row])
            if teacher is not None:
                priors.append(prior.detach().to(device=device, dtype=torch.float32))
                terminal_w.append(w_bc.detach().to(device=device, dtype=torch.float32))
            if far_cam is not None:
                fars.append(far_u8)
            frames.append(obs)
            propris.append(prop)
            actions.append(action.detach())
            logps.append(logp.detach())
            values.append(value.detach())
            rewards.append(reward)
            dones.append(done)
            obs_next = state.obs["obs"][:, :12].detach().clone()
            if teacher is not None:
                teacher.after_step(ended)
            ids = np.flatnonzero(ended)
            if ids.size:
                reset_obs, _info = env.reset(torch.as_tensor(ids, dtype=torch.int64,
                                                             device=env.device))
                fresh = reset_obs["obs"] if isinstance(reset_obs, dict) else reset_obs
                fresh = torch.as_tensor(fresh).detach()
                if fresh.shape[0] == len(ids):
                    obs_next[torch.as_tensor(ids, device=obs_next.device)] = fresh[:, :12]
                else:
                    obs_next[torch.as_tensor(ids, device=obs_next.device)] = \
                        fresh[torch.as_tensor(ids, device=fresh.device), :12]
                if ring is not None:
                    ring.reset(ids)
            obs_cur = obs_next
        with torch.no_grad():
            if camera is not None:
                last_obs = ring.window().to(device)
            else:
                last_obs = obs_cur[:, 6:12].to(device, torch.float32)
            last_far = (fars[-1].to(device).float().div_(255.0)
                        if far_cam is not None else None)
            _, last_value = policy.distribution(
                prepool(last_obs, STEM_POOL) if camera is not None else last_obs,
                obs_cur.to(device, torch.float32), last_far)
        rewards_t = torch.stack(rewards)
        dones_t = torch.stack(dones)
        values_t = torch.stack(values)
        adv, ret = compute_gae(rewards_t, torch.cat([values_t, last_value[None]]),
                               dones_t, args.gamma, args.lam)
        adv_flat = adv.reshape(-1)
        ret_flat = ret.reshape(-1)
        prior_flat = torch.cat(priors) if priors else None
        w_flat = torch.stack(terminal_w).reshape(-1) if terminal_w else None
        far_flat = torch.stack(fars).reshape(-1, *fars[0].shape[1:]) if fars else None
        obs_flat = torch.cat(frames)
        prop_flat = torch.cat(propris)
        act_flat = torch.cat(actions)
        logp_flat = torch.cat(logps)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        n = obs_flat.shape[0]
        idx = torch.randperm(n, device=device)
        stats = None
        for _epoch in range(args.epochs):
            for start in range(0, n, args.minibatch):
                mb = idx[start:start + args.minibatch]
                far_mb = (far_flat[mb.cpu()].to(device).float().div_(255.0)
                          if far_flat is not None else None)
                dist, value = policy.distribution(obs_flat[mb], prop_flat[mb], far_mb)
                logp = dist.log_prob(act_flat[mb]).sum(-1)
                ratio = (logp - logp_flat[mb]).exp()
                a = adv_flat[mb]
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                vloss = F.mse_loss(value, ret_flat[mb])
                ent = dist.entropy().sum(-1).mean()
                loss = pg + 0.5 * vloss - args.entropy * ent
                bc = torch.zeros((), device=device)
                if prior_flat is not None:
                    err = (dist.mean - prior_flat[mb]).square().mean(-1)
                    bc = (err * w_flat[mb]).mean()
                    loss = loss + args.bc_weight * bc
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                stats = (float(pg.detach()), float(vloss.detach()), float(ent.detach()),
                         float(bc.detach()))
        dt = time.perf_counter() - t0
        rate = 100.0 * caught / max(played, 1)
        log.append({"iter": it, "caught": caught, "played": played, "rate": rate,
                    "seconds": round(dt, 1), "pg": stats[0], "vloss": stats[1],
                    "entropy": stats[2]})
        if (it + 1) % 5 == 0 or it == 0:
            print(f"[vrl {it:03d}] episodes {caught}/{played} = {rate:.1f}%  "
                  f"reward/step {rewards_t.mean().item():+.4f}  pg {stats[0]:+.4f} "
                  f"v {stats[1]:.4f} ent {stats[2]:.2f}  {dt:.1f}s", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": policy.state_dict(), "meta": meta}, args.out)
    dt = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "meta": meta}, args.out)
    summary = {"envs": args.envs, "steps": args.steps, "iters": len(log),
               "episodes": played, "caught": caught,
               "catch_rate": caught / max(played, 1), "wall_s": round(dt, 1),
               "obs": args.obs, "bc_weight": args.bc_weight, "radius": args.radius,
               "serve_speed": list(params.speed_range), "history": log}
    (args.out.parent / "metrics.json").write_text(json.dumps(summary, indent=1))
    print("[vrl] " + json.dumps({k: summary[k] for k in
                                 ("episodes", "caught", "catch_rate", "wall_s")}), flush=True)
    if far_cam is not None:
        far_cam.close()
    if camera is not None:
        camera.close()
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco",
                    help="UniLab physics backend (mjwarp = GPU physics; mujoco = CPU)")
    ap.add_argument("--arch", choices=("v1", "v2"), default="v2",
                    help="v2 = pure-vision GroupNorm+TopK+GRU + asym critic; v1 = legacy")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=128, help="rollout steps per iteration")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=4, help="PPO epochs per iteration")
    ap.add_argument("--minibatch", type=int, default=256,
                    help="v1 only: minibatch size")
    ap.add_argument("--chunk-len", type=int, default=32,
                    help="v2 only: BPTT chunk length along time (divides --steps)")
    ap.add_argument("--chunk-envs", type=int, default=2,
                    help="v2 only: envs per recurrent minibatch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=1e-3)
    ap.add_argument("--bc-weight", type=float, default=0.0,
                    help="teacher regulariser: MSE(mean action, teacher PD action)")
    ap.add_argument("--aux-weight", type=float, default=2.0,
                    help="v2 only: 2D ball-localization heatmap + coord loss weight")
    ap.add_argument("--ball3d-weight", type=float, default=2.0,
                    help="v2 only: training-only 3D ball pos/vel aux supervision on GRU")
    ap.add_argument("--bc-warmup-iters", type=int, default=60,
                    help="v2 only: Phase-1 online DAgger+Aux iterations before PPO")
    ap.add_argument("--dagger-beta-init", type=float, default=0.5,
                    help="v2 only: initial teacher rollout probability in Phase 1")
    ap.add_argument("--ppo-lr", type=float, default=1e-4,
                    help="v2 only: learning rate after Phase-1 -> Phase-2 transition")
    ap.add_argument("--terminal-bc-mult", type=float, default=1.0)
    ap.add_argument("--terminal-dist", type=float, default=1.0)
    ap.add_argument("--terminal-time", type=float, default=1.5, metavar="SECONDS",
                    help="v2: time-to-crossing window (s) for BC weighting; 0 uses --terminal-dist")
    ap.add_argument("--init", type=Path, default=None,
                    help="warm start a checkpoint (same arch)")
    ap.add_argument("--far", action="store_true",
                    help="add a narrow-FOV far band so the ball is visible from the serve")
    ap.add_argument("--stereo", action="store_true",
                    help="v2 only: rectified stereo pair (0.60m baseline) for metric depth")
    ap.add_argument("--stereo-world-frame", action="store_true",
                    help="v2 stereo: emit base-frame ball position (9-d geometry) using proprio yaw")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="v2 stereo: disable activation checkpointing and batch L/R encoders")
    ap.add_argument("--bc-p2-mult", type=float, default=0.5,
                    help="v2: Phase-2 BC loss multiplier (default 0.5)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="v2: save an iter-suffixed snapshot every N iterations (0=off)")
    ap.add_argument("--stereo-height", type=int, default=360)
    ap.add_argument("--stereo-width", type=int, default=480)
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="v2 only: gradient accumulation minibatches per optimizer step")
    ap.add_argument("--target-kl", type=float, default=0.05,
                    help="v2 only: early-stop PPO epochs when mean epoch KL > 1.5 * target")
    ap.add_argument("--far-height", type=int, default=720)
    ap.add_argument("--far-width", type=int, default=1280)
    ap.add_argument("--far-every", type=int, default=2,
                    help="render the far band every k control steps (v2 defaults to 1)")
    ap.add_argument("--far-pool2", type=int, default=2,
                    help="max-pool the stored band (v2 defaults to 1 on 360x480)")
    ap.add_argument("--obs", choices=("pixels", "track"), default="pixels",
                    help="pixels = end-to-end camera; track = v1 ablation only")
    ap.add_argument("--radius", type=float, default=0.5,
                    help="fixed serve aim radius [m]; ignored when --radius-range is given")
    ap.add_argument("--radius-range", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"),
                    help="randomise the serve aim radius per serve in [LO, HI]")
    ap.add_argument("--serve-speed", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dr", action="store_true",
                    help="domain-randomise light/colour/camera pose + photometric jitter")
    ap.add_argument("--dr-seed", type=int, default=7)
    ap.add_argument("--dr-strength", type=float, default=1.0)
    ap.add_argument("--dr-phys", action="store_true",
                    help="physics DR: mass, friction, joint damping/frictionloss")
    ap.add_argument("--dr-phys-strength", type=float, default=1.0)
    ap.add_argument("--bg-dr", action="store_true",
                    help="v2: fast in-place MuJoCo textured background DR (per-iter & per-group)")
    ap.add_argument("--bg-groups", type=int, default=4,
                    help="number of distinct textured background groups per iteration")
    ap.add_argument("--photo-aug", action="store_true",
                    help="v2: GPU brightness/gain/noise augmentation on minibatches")
    ap.add_argument("--scene-dr", action="store_true",
                    help="v1: scene-level XML rebuild every --scene-dr-every iterations")
    ap.add_argument("--scene-dr-every", type=int, default=50)
    ap.add_argument("--scene-seed", type=int, default=11)
    ap.add_argument("--timebox", type=float, default=1200.0)
    ap.add_argument("--out", type=Path, default=RUNS / "vrl/ppo.pt")
    ap.add_argument("--T", type=int, default=DEFAULT_T)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.terminal_bc_mult != 1.0:
        if args.terminal_bc_mult < 0.0:
            ap.error("--terminal-bc-mult must be >= 0")
        if args.terminal_dist <= 0.0:
            ap.error("--terminal-dist must be > 0")
        if args.bc_weight <= 0.0:
            print("[vrl] terminal-bc has no effect without --bc-weight > 0", flush=True)
    if args.terminal_time < 0.0:
        ap.error("--terminal-time must be >= 0")
    if args.scene_dr and args.scene_dr_every < 1:
        ap.error("--scene-dr-every must be >= 1")
    if args.stereo and args.far:
        ap.error("--stereo and --far are mutually exclusive")
    if args.stereo_world_frame and not args.stereo:
        ap.error("--stereo-world-frame requires --stereo")

    import eval_va as ev

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.arch == "v2":
        if args.obs != "pixels":
            ap.error("--arch v2 requires --obs pixels")
        _train_v2(args, ev)
    else:
        _train_v1(args, ev)


if __name__ == "__main__":
    main()
