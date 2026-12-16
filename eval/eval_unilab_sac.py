"""Evaluate a UniLab SAC catch checkpoint in its training environment.

The training log's ``reward/catch`` is not a catch rate, and the MotrixSim
viewer scores against a different scene/serve sampler, so this script steps the
UniLab manager env exactly as the collector does and counts
``Episode_Termination/<term>`` events (the same per-term counters the trainer
aggregates).

    python eval/eval_unilab_sac.py --ckpt <run>/model_58000.pt \
        --task tc_catch_wheel_fast/mjwarp --episodes 256
    python eval/eval_unilab_sac.py --ckpt ... --task tc_catch_wheel_fastv2/mjwarp \
        --radius 4.9 --vmax 5.0 5.5 3.6 --accel 8.0 8.0 --decel 6.0 6.0 \
        --yaw-accel 4.5

Run from the repository root with the UniLab conda env (``ms``), and with
``PYTHONPATH`` containing the UniLab source tree when it is not installed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
def _unilab_conf() -> Path:
    """UniLab's SAC config dir: ``$UNILAB_CONF``, the installed package, or the dev tree."""
    env = os.environ.get("UNILAB_CONF")
    if env:
        return Path(env)
    try:
        import unilab

        p = Path(unilab.__file__).resolve().parent / "conf" / "sac"
        if p.is_dir():
            return p
    except Exception:
        pass
    return Path("/home/yangg/data/dev/UniLab/src/unilab/conf/sac")


UNILAB_CONF = _unilab_conf()


class SACActor(torch.nn.Module):
    """Deterministic actor: ``tanh(mean)`` + the checkpoint's action affine."""

    def __init__(self, obs_dim: int = 61, hidden: int = 512, action_dim: int = 3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden // 2), torch.nn.LayerNorm(hidden // 2), torch.nn.SiLU(),
            torch.nn.Linear(hidden // 2, hidden // 4), torch.nn.LayerNorm(hidden // 4),
            torch.nn.SiLU(),
        )
        self.fc_mu = torch.nn.Linear(hidden // 4, action_dim)
        self.fc_logstd = torch.nn.Linear(hidden // 4, action_dim)
        self.register_buffer("action_scale", torch.ones(action_dim))
        self.register_buffer("action_bias", torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc_mu(self.net(obs))) * self.action_scale + self.action_bias

    def sample(self, obs: torch.Tensor) -> torch.Tensor:
        """Stochastic SAC action: tanh(mu + std * eps), as the collector samples."""
        h = self.net(obs)
        std = self.fc_logstd(h).exp()
        return torch.tanh(self.fc_mu(h) + std * torch.randn_like(std)) * (
            self.action_scale) + self.action_bias


def compose_cfg(task: str):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(UNILAB_CONF), version_base="1.3"):
        return compose(
            config_name="config",
            overrides=[f"task={task}", f"hydra.searchpath=[file://{REPO}/unilab_conf/sac]"],
        )


def install_fixed_serves(params, count: int, envs: int, seed: int = 1234):
    """Hand every episode one serve from a seeded pool, in reset order.

    Returns ``(outcome, serve_of_env, done)``: ``outcome[i]`` becomes 0/1 once
    the episode served by pool entry ``i`` ends, so checkpoints evaluated with the
    same ``count`` are compared on exactly the same serves. Without this the
    stock reset samples a fresh serve per episode from ``env.rng`` and a
    5-point gap can be pure sampling noise (observed: 23.9% vs 35.1% for one
    checkpoint at 192 vs 512 episodes).

    Must run **before** the env is built: the event manager binds the function
    object from the config at construction time.
    """
    import catch_tasks.manager_terms as met
    from unilab.managers.rng import ManagerRng

    # extra trailing serves absorb episodes that end after the scored set; they
    # are never scored, so the scored set is exactly ``count`` unique serves.
    total = count + envs
    rng = ManagerRng.seeded(seed, device="cpu")
    spawn, vel = met.sample_serves(
        rng, total, "cpu",
        speed_range=tuple(params.speed_range),
        radius=float(params.radius),
        aim=tuple(params.aim),
    )
    outcome = np.full(total, -1, dtype=np.int8)
    serve_of_env = np.full(envs, -1, dtype=np.int64)
    round_of_env = np.zeros(envs, dtype=np.int64)
    prior_serve = np.full(envs, -1, dtype=np.int64)
    cursor = {"next": 0, "slice": (0, 0)}
    original = met.reset_catch_wheel

    def reset_wheel(env, env_ids, **kwargs):
        n = int(env_ids.numel())
        if n == 0:
            return
        # Remember which serve the ending episode had: the autoreset hands out a
        # new one inside the same step, so after env.step() serve_of_env already
        # points at the next episode.  The caller credits the outcome to
        # prior_serve below.
        rows = env_ids.detach().cpu().numpy()
        prior_serve[rows] = serve_of_env[rows]
        round_of_env[rows] += 1
        start = cursor["next"]
        cursor["next"] += n
        if start + n > total:                      # pool exhausted: stop serving new pairings
            start = 0
            cursor["next"] = n
        serve_of_env[env_ids.detach().cpu().numpy()] = np.arange(start, start + n)
        cursor["slice"] = (start, start + n)
        original(env, env_ids, **kwargs)

    def take(_rng, n: int, dev, **_kwargs):
        start, stop = cursor["slice"]
        assert stop - start == n, f"serve slice {stop - start} != resets {n}"
        return spawn[start:stop].to(dev), vel[start:stop].to(dev)

    met.reset_catch_wheel = reset_wheel
    met.sample_serves = take
    return outcome, serve_of_env, prior_serve, round_of_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="tc_catch_wheel_fast/mjwarp",
                    help="hydra task config, e.g. tc_catch_wheel_fast/mjwarp")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--speed", type=float, nargs=2, default=None, help="override serve speed range")
    ap.add_argument("--radius", type=float, default=None, help="override first-bounce radius")
    ap.add_argument("--aim", type=float, nargs=2, default=None, help="override aim point")
    ap.add_argument("--vmax", type=float, nargs=3, default=None,
                    help="override action vmax (forward, left, yaw)")
    ap.add_argument("--accel", type=float, nargs=2, default=None)
    ap.add_argument("--decel", type=float, nargs=2, default=None)
    ap.add_argument("--yaw-accel", type=float, default=None)
    ap.add_argument("--stochastic", action="store_true",
                    help="sample from log_std instead of using the mean")
    ap.add_argument("--max-steps", type=int, default=0, help="hard control-step cap (0 = auto)")
    ap.add_argument("--verbose", action="store_true", help="print progress every 20 control steps")
    ap.add_argument("--fixed-serves", type=int, default=0,
                    help="evaluate on one seeded serve pool of this size (paired across checkpoints)")
    ap.add_argument("--pool-seed", type=int, default=1234, help="seed of the fixed serve pool")
    ap.add_argument("--backend", default=None,
                    help="override training.sim_backend (e.g. motrix to check sim2sim transfer)")
    ap.add_argument("--round-stats", action="store_true",
                    help="tally catches by episode index per env (diagnoses carry-over state)")
    ap.add_argument("--stats", action="store_true",
                    help="report chassis yaw-rate / tilt statistics over the rollout")
    args = ap.parse_args()

    cfg = compose_cfg(args.task)
    OmegaConf.set_struct(cfg, False)   # the CLI may add keys the task yaml omits
    params = cfg.env.events.reset_catch.params
    if args.speed is not None:
        params.speed_range = list(args.speed)
    if args.radius is not None:
        params.radius = float(args.radius)
    if args.aim is not None:
        params.aim = list(args.aim)
    act_cfg = cfg.env.actions.wheel_drive
    if args.vmax is not None:
        act_cfg.vmax = list(args.vmax)
    if args.accel is not None:
        act_cfg.accel = list(args.accel)
    if args.decel is not None:
        act_cfg.decel = list(args.decel)
    if args.yaw_accel is not None:
        act_cfg.yaw_accel = float(args.yaw_accel)
    if args.backend is not None:
        cfg.training.sim_backend = args.backend
    # Without this the env draws its own seed (secrets.randbits) and the
    # bootstrap staggers initial episode counters at random.
    cfg.seed = args.seed

    # The task config points its terms at the repo-vendored ``catch_tasks`` module;
    # the env registry stays UniLab's (its own copy owns the env names), exactly
    # as during training.
    sys.path.insert(0, str(REPO))

    from unilab.base.env_factory import registry_env_factory
    from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override

    task_name, backend = cfg.training.task_name, cfg.training.sim_backend
    override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=REPO)
    fixed = (install_fixed_serves(params, args.fixed_serves, args.envs, args.pool_seed)
             if args.fixed_serves else None)
    round_counts: dict[int, list[int]] = {}
    env = registry_env_factory(task_name, backend)(args.envs, override)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    actor = SACActor(obs_dim=ck["actor"]["net.0.weight"].shape[1], hidden=args.hidden,
                     action_dim=ck["actor"]["fc_mu.weight"].shape[0])
    actor.load_state_dict(ck["actor"], strict=True)
    actor.eval()

    torch.manual_seed(args.seed)
    stats = {"wz": [], "wz_cmd": [], "tilt": []} if args.stats else None
    counts: dict[str, int] = {}
    ep_steps = 0
    limit = args.max_steps or args.episodes * 400
    started = time.perf_counter()
    try:
        state = env.init_state()
        # The bootstrap staggers episode counters (0..max) so rows desynchronize;
        # for evaluation that silently truncates the first episode of each row.
        state.info["steps"].zero_()
        env.episode_length_buf.zero_()
        while (fixed is not None or sum(counts.values()) < args.episodes) and ep_steps < limit:
            obs = state.obs["obs"].detach().float().cpu()
            with torch.no_grad():
                action = actor.sample(obs) if args.stochastic else actor(obs)
            state = env.step(action.to(state.reward.device))
            ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
            if stats is not None:
                from catch_tasks.manager_terms import _robot, _robot_ang_vel
                keep = ~torch.as_tensor(ended, device=state.reward.device)
                if keep.any():
                    _, quat, _ = _robot(env)
                    wz = _robot_ang_vel(env)[:, 2]
                    qx, qy = quat[:, 1], quat[:, 2]   # UniLab torch quats are (w, x, y, z)
                    tilt = torch.rad2deg(torch.acos(
                        torch.clamp(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
                    cmd = action[:, 2].detach().abs() * float(act_cfg.get("vmax", [4.0, 4.5, 3.0])[2])
                    stats["wz"].append(wz[keep].abs().detach().cpu())
                    stats["wz_cmd"].append(cmd[keep.cpu()].detach().cpu())
                    stats["tilt"].append(tilt[keep].detach().cpu())
            if fixed is not None:
                outcome, prior = fixed[0], fixed[2]
                caught = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
                rows = np.flatnonzero(ended)
                served = prior[rows]
                outcome[served[served >= 0]] = caught[rows][served >= 0]
                if args.round_stats:
                    rnd = fixed[3][rows] - 1
                    for r, c in zip(rnd, caught[rows]):
                        slot = round_counts.setdefault(int(r), [0, 0])
                        slot[0] += int(c); slot[1] += 1
            for section in (state.info, state.info.get("log", {})):
                for key, value in section.items():
                    if key.startswith("Episode_Termination/"):
                        name = key.split("/", 1)[1]
                        counts[name] = counts.get(name, 0) + int(value)
            ep_steps += 1
            if fixed is not None and (fixed[0][:args.fixed_serves] >= 0).all():
                break
            if args.verbose and ep_steps % 20 == 0:
                print(f"  step {ep_steps:5d}  {ep_steps / (time.perf_counter() - started):6.1f} "
                      f"steps/s  episodes {sum(counts.values())}  {counts}", flush=True)
    finally:
        env.close()

    total = sum(counts.values())
    caught = counts.get("caught", 0)
    paired = None if fixed is None else fixed[0]
    print(f"checkpoint  {args.ckpt}")
    print(f"task        {args.task}  serve {OmegaConf.to_container(params)}")
    print(f"action      vmax={list(act_cfg.get('vmax', [4.0, 4.5, 3.0]))} "
          f"accel={list(act_cfg.get('accel', [3.5, 2.5]))} "
          f"decel={list(act_cfg.get('decel', [5.0, 5.0]))} "
          f"yaw_accel={act_cfg.get('yaw_accel', 3.0)}")
    for name in sorted(counts):
        print(f"  {name:12s} {counts[name]:6d}  {100.0 * counts[name] / max(total, 1):5.1f}%")
    print(f"CATCH RATE  {caught}/{total} = {100.0 * caught / max(total, 1):.1f}%")
    if stats is not None and stats["wz"]:
        wz = torch.cat(stats["wz"]).numpy()
        cmd = torch.cat(stats["wz_cmd"]).numpy()
        tilt = torch.cat(stats["tilt"]).numpy()
        print(f"YAW |wz|    mean {wz.mean():.2f}  p95 {np.percentile(wz, 95):.2f}  "
              f"max {wz.max():.2f} rad/s   |cmd| mean {cmd.mean():.2f}")
        print(f"YAW >1.5    {100.0 * np.mean(wz > 1.5):.1f}% of steps   "
              f">2.5 {100.0 * np.mean(wz > 2.5):.1f}%")
        print(f"TILT        mean {tilt.mean():.1f}  max {tilt.max():.1f} deg")
    if args.round_stats and round_counts:
        for r in sorted(round_counts):
            c, n = round_counts[r]
            print(f"ROUND {r:2d}    {c}/{n} = {100.0 * c / max(n, 1):.1f}%")
    if paired is not None:
        scored = paired[:args.fixed_serves]
        done = scored >= 0
        print(f"PAIRED      {int(scored[done].sum())}/{int(done.sum())} = "
              f"{100.0 * scored[done].sum() / max(int(done.sum()), 1):.1f}%  "
              f"(fixed serve pool {len(scored)}, {int((~done).sum())} unfinished)")


if __name__ == "__main__":
    main()
