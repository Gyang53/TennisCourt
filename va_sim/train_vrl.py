"""PPO with a camera encoder on ``tc_catch_wheel_narrow/mujoco`` -- visual RL.

This is the *learned* counterpart of the analytic pipeline in ``va_sim/eval_va.py``:
the observation is the camera (no privileged ball state), the action is the
3-d normalised wheel command, and the reward is the task's own ``CatchReward``
(potential shaping + crossing bonus + catch + goal pull).  No teacher actions are
used -- unlike ``train_va.py``, which is behaviour cloning.

    PY=/home/yangg/data/miniforge3/envs/ms/bin/python
    $PY va_sim/train_vrl.py --envs 16 --steps 128 --iters 200 \
        --radius 0.5 --serve-speed 12 16 --out va_sim/runs/vrl/ppo.pt

Obs: T=4 stacked VACam frames (192x256, EGL, 50 Hz) -> 4x stem pool -> 48x64,
plus the 12-d proprio vector.  ``--obs pixels`` (default) is the true end-to-end
setup; ``--obs track`` replaces the frames with the six ball-state channels of a
perfect detector (``obs[6:12]``), which isolates "how much is perception".
"""

from __future__ import annotations

import argparse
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


# ------------------------------------------------------------------- policy
class VRLPolicy(nn.Module):
    """Frames ``(B, T*3, H, W)`` in [0,1] (or a track vector) + proprio -> Gaussian."""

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
                # far band: the ball is 5.2 px @20 m at 720p, 2.6 px after the 2x
                # stem pool; the (6, 12) readout keeps ~1.8 m bins at 20 m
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
        # sigma=1 at init means full-scale random wheel commands at 50 Hz: the
        # potential shaping then averages to zero and the value function collapses
        # to the mean return (measured: entropy pinned at 4.3, 0.2% catch in 1400
        # episodes).  0.13 is ~0.5 m/s of wheel-command noise.
        self.log_std = nn.Parameter(torch.full((self.action_dim,), -2.0))
        # optional gated terminal residual (finetune_terminal.py): off unless the
        # checkpoint meta opts in, so old checkpoints load strict=True unchanged
        self.terminal_head = bool(meta.get("terminal_head", False))
        if self.terminal_head:
            self.term_gate = nn.Linear(hidden, 1)
            self.term_head = nn.Sequential(
                nn.Linear(hidden, 64), nn.ReLU(inplace=True),
                nn.Linear(64, self.action_dim))
            # gate sigmoid(0) = 0.5 times a zero residual -> base action at init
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
        """Gated terminal residual (requires ``terminal_head``); exactly 0 at init."""
        return torch.sigmoid(self.term_gate(h)) * self.term_head(h)

    def mu(self, h):
        """Pre-tanh action: the base linear mean plus the gated residual."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=128, help="rollout steps per iteration")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=4, help="PPO epochs per iteration")
    ap.add_argument("--minibatch", type=int, default=256,
                    help="use 32-64 with --far (the 213x640 band activations are large)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=1e-3)
    ap.add_argument("--bc-weight", type=float, default=0.0,
                    help="teacher regulariser: MSE(mean action, teacher PD action) "
                         "added to the PPO loss (DAgger-style prior; the teacher "
                         "sees the privileged state, the policy does not)")
    ap.add_argument("--terminal-bc-mult", type=float, default=1.0,
                    help="multiply the BC weight by up to this for samples whose "
                         "ball xy distance is below --terminal-dist (1.0 = off)")
    ap.add_argument("--terminal-dist", type=float, default=1.0,
                    help="ball xy distance (m) under which --terminal-bc-mult "
                         "ramps the BC weight linearly from 1 to the mult")
    ap.add_argument("--init", type=Path, default=None,
                    help="warm start a VRLPolicy checkpoint (same obs mode)")
    ap.add_argument("--far", action="store_true",
                    help="add a narrow-FOV far band (720p, no pooling) so the ball "
                         "is visible from the serve, not just the last 0.5 s")
    ap.add_argument("--far-height", type=int, default=720)
    ap.add_argument("--far-width", type=int, default=1280)
    ap.add_argument("--far-every", type=int, default=2,
                    help="render the far band every k control steps (cached between: "
                         "the early trajectory moves ~0.3 m per step)")
    ap.add_argument("--far-pool2", type=int, default=2,
                    help="max-pool the stored band by this (2 -> 213x640, ball 2.6 px @20 m)")
    ap.add_argument("--obs", choices=("pixels", "track"), default="pixels",
                    help="pixels = end-to-end camera; track = the six ball-state "
                         "channels a perfect detector would give (ablation)")
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--serve-speed", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dr", action="store_true",
                    help="domain-randomise the camera obs: light/colour/camera pose "
                         "per iteration + shared photometric jitter (default off)")
    ap.add_argument("--dr-seed", type=int, default=7)
    ap.add_argument("--dr-strength", type=float, default=1.0)
    ap.add_argument("--dr-phys", action="store_true",
                    help="physics DR: reset-randomise body mass, wheel friction, "
                         "joint damping/frictionloss and drive gains (default off)")
    ap.add_argument("--dr-phys-strength", type=float, default=1.0,
                    help="physics-DR strength (0 = no-op, 1 = full bands)")
    ap.add_argument("--scene-dr", action="store_true",
                    help="scene-level DR: regenerate skybox/court/ground/backdrop/"
                         "clutter every --scene-dr-every iterations and rebuild the "
                         "env + cameras on the variant (default off)")
    ap.add_argument("--scene-dr-every", type=int, default=50,
                    help="iterations between scene variants (default 50)")
    ap.add_argument("--scene-seed", type=int, default=11,
                    help="scene-variant seed (default 11)")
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
            print("[vrl] terminal-bc has no effect without --bc-weight > 0",
                  flush=True)
        print(f"[vrl] terminal-bc weight mult={args.terminal_bc_mult} "
              f"dist={args.terminal_dist} m", flush=True)
    if args.scene_dr and args.scene_dr_every < 1:
        ap.error("--scene-dr-every must be >= 1")

    import eval_va as ev

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    cfg, override, params, act_cfg = ev.build_cfg(
        args.seed, args.radius, args.serve_speed, phys_dr=args.dr_phys,
        phys_seed=args.dr_seed, phys_strength=args.dr_phys_strength)
    env, state = ev.make_env(cfg, override, args.envs)
    if args.dr_phys:
        print(f"[vrl] physics DR seed={args.dr_seed} "
              f"strength={args.dr_phys_strength}", flush=True)
    meta = {
        "T": args.T, "H": args.height, "W": args.width, "state_dim": 12,
        "action_dim": 3, "obs": args.obs, "stem": STEM_POOL, "hidden": 256,
        "far": bool(args.far and args.obs == "pixels"),
        "far_render": [args.far_height, args.far_width], "far_pool2": args.far_pool2,
        "serve_speed": [float(v) for v in params.speed_range],
        "radius": float(params.radius), "task": ev.TASK,
    }
    dr = None
    if args.dr:
        from dr import DomainRand

        dr = DomainRand(args.dr_seed, strength=args.dr_strength)
        print(f"[vrl] domain randomisation seed={args.dr_seed} "
              f"strength={args.dr_strength}", flush=True)

    def make_cams(dev_env):
        """VACam (+ far band) on ``dev_env``, reshaped for the storage pool.

        Updates ``meta``'s far geometry so a scene rebuild keeps the checkpoint
        contract; ``band == (0, 0)`` without the far stream.
        """
        cam = ev.VACam(dev_env, args.height, args.width) if args.obs == "pixels" else None
        far = None
        band = (0, 0)
        if meta["far"]:
            far = ev.FarCam(dev_env, height=args.far_height, width=args.far_width, pool=1)
            # the band height must divide the storage pool (427 is odd at 720p)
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
        """Rebuild env + cameras on ``scene_rand``'s variant for ``cycle``.

        The policy/optimiser are untouched; ``make_env`` bootstraps the reset
        and zeroes the episode counters, so the fresh env starts untruncated.
        """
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
            scene_file=variant["path"])
        env, state = ev.make_env(cfg, override, args.envs)
        camera, far_cam, (band_h, band_w) = make_cams(env)
        ring = (ev.FrameRing(args.envs, args.T, args.height, args.width)
                if camera is not None else None)
        if teacher is not None:
            teacher.attach(env)
        print(f"[vrl] scene cycle {cycle}: {variant['desc']}", flush=True)

    caught = played = 0
    ep_returns = []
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
                        band = far_cam.render(snap)      # (n, h, w, 3) uint8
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
                    # channels 6-8 are ball relative position / 5 (base_state),
                    # so the metric xy distance is 5 * norm.
                    d_ball = 5.0 * prop[:, 6:8].norm(dim=-1)
                    w_bc = 1.0 + (args.terminal_bc_mult - 1.0) * torch.clamp(
                        1.0 - d_ball / args.terminal_dist, 0.0, 1.0)
            # the UniLab mujoco backend is a CPU env: the action contract is CPU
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
        # last value for bootstrapping
        with torch.no_grad():
            if camera is not None:
                snap = np.asarray(env.get_physics_state_snapshot())
                last_obs = ring.window().to(device)
            else:
                last_obs = obs_cur[:, 6:12].to(device, torch.float32)
            last_far = (fars[-1].to(device).float().div_(255.0)
                        if far_cam is not None else None)
            _, last_value = policy.distribution(
                prepool(last_obs, STEM_POOL) if camera is not None else last_obs,
                obs_cur.to(device, torch.float32), last_far)
        rewards_t = torch.stack(rewards)                     # (S, N)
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
        for epoch in range(args.epochs):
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


if __name__ == "__main__":
    main()
