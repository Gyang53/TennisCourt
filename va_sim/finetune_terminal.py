"""Supervised finetune of the gated terminal residual head on a frozen VRL policy.

Collects DAgger-style samples by rolling the base ``VRLPolicy`` out
deterministically, keeps every terminal-window sample (ball xy distance below
``--terminal-dist``) plus a 10% subsample of the rest, and trains only
``term_gate``/``term_head`` on terminal targets (the privileged teacher action)
and non-terminal targets (the base action, so the residual stays 0 there).
No PPO, no gradients into the base trunk.

    python va_sim/finetune_terminal.py --ckpt va_sim/runs/vrl_far960/ppo.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval", REPO / "va_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RUNS = Path(__file__).resolve().parent / "runs"
NONTERMINAL_KEEP = 0.1
RES_L2 = 1e-3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="base VRLPolicy checkpoint")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=64, help="rollout steps per collect iteration")
    ap.add_argument("--collect-iters", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--terminal-dist", type=float, default=1.0,
                    help="ball xy distance (m) under which samples are terminal")
    ap.add_argument("--bands", nargs="+", default=None, metavar="LO:HI",
                    help="collect terminal samples from each serve band (default: the base checkpoint band)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--timebox", type=float, default=600.0, help="collection budget (s)")
    ap.add_argument("--out", type=Path, default=RUNS / "vrl_terminal_head/ppo.pt")
    args = ap.parse_args()

    import eval_va as ev
    from train_vrl import STEM_POOL, VRLPolicy, prepool

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_meta = dict(ck["meta"])
    meta = dict(base_meta, terminal_head=True)
    policy = VRLPolicy(meta)
    missing, unexpected = policy.load_state_dict(ck["model"], strict=False)
    print(f"[term] base {args.ckpt} missing={list(missing)} "
          f"unexpected={list(unexpected)}", flush=True)
    expected = {k for k in missing if not k.startswith(("term_gate", "term_head"))}
    if expected or unexpected:
        sys.exit(f"[term] base weights do not fit the policy: {sorted(expected)} "
                 f"{sorted(unexpected)}")
    policy.requires_grad_(False)
    trainable = [*policy.term_gate.parameters(), *policy.term_head.parameters()]
    for p in trainable:
        p.requires_grad_(True)
    policy.to(device)
    opt = torch.optim.Adam(trainable, lr=args.lr, eps=1e-5)

    bands = [[float(v) for v in spec.split(":")] for spec in args.bands] \
        if args.bands else [list(base_meta.get("serve_speed") or [12.0, 16.0])]
    iters_per = max(1, args.collect_iters // len(bands))
    print(f"[term] bands {bands}  iters/band {iters_per}", flush=True)
    obs_buf, far_buf, prop_buf, tgt_buf, term_buf = [], [], [], [], []
    n_term = n_non = 0
    caught = played = 0
    started = time.perf_counter()
    policy.eval()
    steps_done = 0
    for bi, band in enumerate(bands):
        if time.perf_counter() - started > args.timebox:
            break
        cfg, override, _params, act_cfg = ev.build_cfg(
            0, base_meta.get("radius"), base_meta.get("serve_speed"))
        env, state = ev.make_env(cfg, override, args.envs)
        camera = ev.VACam(env, policy.H, policy.W) if policy.obs == "pixels" else None
        ring = ev.FrameRing(args.envs, policy.T, policy.H, policy.W) if camera else None
        far_cam = None
        band_h = band_w = 0
        if policy.far:
            far_render = base_meta.get("far_render", [720, 960])
            far_cam = ev.FarCam(env, height=int(far_render[0]),
                                width=int(far_render[1]), pool=1)
            pool2 = int(meta.get("far_pool2", 2))
            h_raw = far_cam.crop[1] - far_cam.crop[0]
            h_even = h_raw - h_raw % pool2
            far_cam.crop = (far_cam.crop[1] - h_even, far_cam.crop[1])
            far_cam.h = h_even
            far_cam.ph = h_even // far_cam.pool
            band_h = h_even // pool2
            band_w = far_cam.w // pool2
            for key, val in (("far_render", [int(far_render[0]), int(far_render[1])]),
                             ("far_pool2", pool2),
                             ("far_h", band_h), ("far_w", band_w),
                             ("far_crop", [far_cam.crop[0], far_cam.crop[1]])):
                if base_meta.get(key) != val:
                    print(f"[term] meta {key}: {base_meta.get(key)} -> {val}", flush=True)
                meta[key] = val
        teacher = ev.TeacherSource(act_cfg)
        teacher.attach(env)

        obs_cur = state.obs["obs"][:, :12].detach().clone()
        for it in range(args.collect_iters):
            if time.perf_counter() - started > args.timebox:
                print(f"[term] timebox {args.timebox:.0f}s at collection {it}", flush=True)
                break
            for step in range(args.steps):
                steps_done += 1
                if camera is not None:
                    snap = np.asarray(env.get_physics_state_snapshot())
                    ring.push(camera.render(snap))
                    obs = prepool(ring.window().to(device), STEM_POOL)
                    far_u8 = None
                    if far_cam is not None:
                        far_raw = far_cam.render(snap)       # (n, h, w, 3) uint8
                        if meta["far_pool2"] > 1:
                            p = meta["far_pool2"]
                            far_raw = far_raw.reshape(far_raw.shape[0], band_h, p,
                                                      band_w, p, 3).max(axis=(2, 4))
                        far_u8 = torch.from_numpy(np.ascontiguousarray(far_raw.transpose(0, 3, 1, 2)))
                else:
                    obs = obs_cur[:, 6:12].to(device, torch.float32)
                    far_u8 = None
                prop = obs_cur.to(device, torch.float32)
                with torch.no_grad():
                    far_t = far_u8.to(device).float().div_(255.0) if far_u8 is not None else None
                    base_act = policy.act(obs, prop, far_t, deterministic=True)
                teacher_act = teacher.act(env, state, np.ones(args.envs, dtype=bool),
                                          None, None)
                teacher_act = teacher_act.detach().to(device=device, dtype=torch.float32)
                # channels 6-8 are ball relative position / 5 (base_state)
                d_ball = 5.0 * prop[:, 6:8].norm(dim=-1)
                term = d_ball < args.terminal_dist
                # terminal -> the privileged teacher; elsewhere -> the base action so
                # the residual is pushed back to zero
                tgt = torch.where(term[:, None], teacher_act, base_act)
                keep = term | (torch.rand(args.envs, device=device) < NONTERMINAL_KEEP)
                n_term += int(term.sum())
                n_non += int((~term).sum())
                if bool(keep.any()):
                    obs_buf.append(obs[keep].cpu())
                    prop_buf.append(prop[keep].cpu())
                    tgt_buf.append(tgt[keep].cpu())
                    term_buf.append(term[keep].cpu())
                    far_buf.append(far_u8[keep.cpu()] if far_u8 is not None else None)
                state = env.step(base_act.detach().to(env.device))
                done = (state.terminated | state.truncated)
                got = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
                ended = done.detach().cpu().numpy().astype(bool)
                for row in np.flatnonzero(ended):
                    played += 1
                    caught += int(got[row])
                teacher.after_step(ended)
                obs_next = state.obs["obs"][:, :12].detach().clone()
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
        if far_cam is not None:
            far_cam.close()
        if camera is not None:
            camera.close()
        env.close()
        print(f"[term] band {band}: terminal {n_term} non-terminal {n_non}"
              f" episodes {caught}/{played}", flush=True)
    collect_s = time.perf_counter() - started
    if not obs_buf:
        sys.exit("[term] no samples collected")
    obs_all = torch.cat(obs_buf)
    far_all = torch.cat(far_buf) if far_buf and far_buf[0] is not None else None
    prop_all = torch.cat(prop_buf)
    tgt_all = torch.cat(tgt_buf)
    term_all = torch.cat(term_buf)
    del obs_buf, far_buf, prop_buf, tgt_buf, term_buf
    n = int(obs_all.shape[0])
    print(f"[term] collected {n} samples from {steps_done} steps "
          f"({args.envs} envs): terminal {n_term} (kept "
          f"{int(term_all.sum())}), non-terminal {n_non} (kept {n - int(term_all.sum())})"
          f"  episodes {caught}/{played}  {collect_s:.1f}s", flush=True)
    if n == 0:
        sys.exit("[term] no samples collected")
    if far_cam is not None:
        far_cam.close()
    if camera is not None:
        camera.close()
    env.close()

    policy.train()
    fi = torch.zeros((), dtype=torch.float32)
    for epoch in range(args.epochs):
        idx = torch.randperm(n)
        total = 0.0
        for start in range(0, n, args.batch):
            mb = idx[start:start + args.batch]
            obs_mb = obs_all[mb].to(device)
            prop_mb = prop_all[mb].to(device)
            far_mb = (far_all[mb].to(device).float().div_(255.0)
                      if far_all is not None else None)
            with torch.no_grad():
                h = policy.trunk(obs_mb, prop_mb, far_mb)
            res = policy.residual(h)
            pred = torch.tanh(policy.mean(h) + res)
            loss = F.mse_loss(pred, tgt_all[mb].to(device)) + RES_L2 * res.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            fi = loss.detach()
            total += float(fi) * len(mb)
        print(f"[term] epoch {epoch} loss {total / n:.5f}", flush=True)
    elapsed = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "meta": meta}, args.out)
    print(f"[term] wrote {args.out}  loss {float(fi):.5f}  "
          f"collected {n} (terminal {int(term_all.sum())})  {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
