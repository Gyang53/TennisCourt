"""Vendored MecanumCatch registrations (idempotent: UniLab may already own them)."""

from __future__ import annotations

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

def _reg_config(name):
    try:
        registry.register_env_config(name, ManagerBasedRlEnvCfg)
    except ValueError:  # already registered by unilab.tasks.catch.mecanum
        pass


def _reg_env(name, factory, sim_backend):
    try:
        registry.register_env(name, factory, sim_backend=sim_backend)
    except ValueError:
        pass


_reg_config("MecanumCatch")
_reg_env("MecanumCatch", make_manager_based_rl_env, sim_backend="mujoco")
_reg_env("MecanumCatch", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_config("MecanumCatchWheel")
_reg_env("MecanumCatchWheel", make_manager_based_rl_env, sim_backend="mujoco")
_reg_env("MecanumCatchWheel", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_config("MecanumCatchWheel4")
_reg_env("MecanumCatchWheel4", make_manager_based_rl_env, sim_backend="mujoco")
_reg_env("MecanumCatchWheel4", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchWheel4", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumCatchWheelFast")
_reg_env("MecanumCatchWheelFast", make_manager_based_rl_env, sim_backend="mujoco")
_reg_env("MecanumCatchWheelFast", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchWheelFast", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumCatchWheelSmooth")
_reg_env("MecanumCatchWheelSmooth", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchWheelSmooth", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumCatchWheelSmoothFast")
_reg_env("MecanumCatchWheelSmoothFast", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchWheelSmoothFast", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumCatchReturn")
_reg_env("MecanumCatchReturn", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchReturn", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumCatchReturnFast")
_reg_env("MecanumCatchReturnFast", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchReturnFast", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumReturnOnly")
_reg_env("MecanumReturnOnly", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumReturnOnly", make_manager_based_rl_env, sim_backend="motrix")
_reg_config("MecanumCatchWheel4Fast")
_reg_env("MecanumCatchWheel4Fast", make_manager_based_rl_env, sim_backend="mjwarp")
_reg_env("MecanumCatchWheel4Fast", make_manager_based_rl_env, sim_backend="motrix")

__all__: list[str] = []
