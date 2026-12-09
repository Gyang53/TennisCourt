"""Physics domain randomisation for the VRL pipeline (default off).

Injects UniLab reset event terms under ``cfg.env.events``; every entry re-samples
its model field from ``env.rng`` on each episode reset.  Ranges are conservative
fractions of the model defaults, scaled linearly by ``strength`` (``0`` is a
no-op, ``1`` is the full band):

* base and ball mass            +-10%   (``randomize_rigid_body_mass``)
* wheel roller geom friction    +-20%   (``geom_friction``)
* wheel joint damping           +-30%   (``JointDamping``)
* wheel joint frictionloss      +-30%   (``JointFrictionloss``)
* drive gains (kp/kv, kd)       +-10%   (``pd_gains``)

The robot's rolling contact happens through the 180 roller collision spheres
(``r1..r9_<FL|FR|RL|RR>_roller_link_col0..4``); the wheel bodies themselves have
no collision geom, so those are the friction targets.  The ball-ground contact
is pinned by the model's explicit ``<pair ... friction=...>`` and the ball-roller
contact is dominated by the roller friction (MuJoCo takes the element-wise max),
so ball/ground friction are not randomised here.

``JointDamping``/``JointFrictionloss`` are local thin subclasses of UniLab's
``_ModelFieldRandomizer`` (the same base ``dof_armature`` uses) because UniLab
ships no public event alias for those two fields, even though the MuJoCo backend
advertises the reset capabilities.

The requested seed is stored on the cfg as ``cfg.phys_dr_seed``; ``make_env``
reseeds ``env.rng`` from it before the bootstrap reset so the held-out eval seed
changes the draws without changing the declared env seed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from unilab.envs.mdp.events import _ModelFieldRandomizer

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers.scene_entity_config import SceneEntityCfg

WHEELS = ("FL", "FR", "RL", "RR")
ROLLERS = range(1, 10)
ROLLER_SPHERES = range(5)

MASS_FRACTION = 0.10
FRICTION_FRACTION = 0.20
JOINT_FRACTION = 0.30
GAIN_FRACTION = 0.10

WHEEL_JOINTS = ("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint")
ROLLER_GEOM_PATTERN = r"^r[1-9]_(FL|FR|RL|RR)_roller_link_col[0-4]$"


def roller_geom_names() -> list[str]:
    """The wheel roller collision spheres, in the model's naming scheme."""
    return [
        f"r{roller}_{wheel}_roller_link_col{sphere}"
        for wheel in WHEELS
        for roller in ROLLERS
        for sphere in ROLLER_SPHERES
    ]


def _torch_defaults(defaults: Any) -> torch.Tensor:
    """Materialize a backend default table as the Torch table the base expects.

    ``Entity.bind_joint_damping_write``/``bind_joint_frictionloss_write`` return
    the host default (NumPy), unlike ``bind_joint_armature_write`` which already
    wraps it as Torch; the shared ``_ModelFieldRandomizer`` samples on Tensors.
    """
    return torch.from_numpy(np.array(defaults, dtype=np.float64, copy=True))


class JointDamping(_ModelFieldRandomizer):
    """Joint damping reset DR (local term; no UniLab event alias exists)."""

    _term_name = "joint_damping"

    def _bind(
        self,
        entity: "Entity",
        asset_cfg: "SceneEntityCfg",
    ) -> tuple[Any, Any, tuple[str, ...]]:
        local_ids, defaults = entity.bind_joint_damping_write(
            asset_cfg.joint_ids,
            term_name=self._term_name,
        )
        names = tuple(entity.joint_names[int(index)] for index in local_ids)
        return torch.as_tensor(local_ids), _torch_defaults(defaults), names

    def _write(self, values: Any, env_ids: Any) -> None:
        self._entity.write_joint_damping_to_sim(
            values,
            self._local_ids,
            env_ids,
            term_name=self._term_name,
        )


class JointFrictionloss(_ModelFieldRandomizer):
    """Joint frictionloss reset DR (local term; no UniLab event alias exists)."""

    _term_name = "joint_frictionloss"

    def _bind(
        self,
        entity: "Entity",
        asset_cfg: "SceneEntityCfg",
    ) -> tuple[Any, Any, tuple[str, ...]]:
        local_ids, defaults = entity.bind_joint_frictionloss_write(
            asset_cfg.joint_ids,
            term_name=self._term_name,
        )
        names = tuple(entity.joint_names[int(index)] for index in local_ids)
        return torch.as_tensor(local_ids), _torch_defaults(defaults), names

    def _write(self, values: Any, env_ids: Any) -> None:
        self._entity.write_joint_frictionloss_to_sim(
            values,
            self._local_ids,
            env_ids,
            term_name=self._term_name,
        )


def _asset(name: str, **selectors: Any) -> dict[str, Any]:
    return {"_target_": "unilab.managers.SceneEntityCfg", "name": name, **selectors}


def _event(func: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"func": func, "mode": "reset", "params": params}


def _band(fraction: float, strength: float) -> list[float]:
    """Multiplier band ``[1 - f*s, 1 + f*s]`` for the uniform scale operation."""
    return [1.0 - fraction * strength, 1.0 + fraction * strength]


def inject_physics_dr(cfg: Any, seed: int, strength: float = 1.0) -> None:
    """Add reset-mode physics DR terms to a composed task cfg (struct off).

    ``seed`` is recorded as ``cfg.phys_dr_seed`` for ``eval_va.make_env`` to
    seed the env RNG before the bootstrap reset.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"physics DR seed must be a non-negative integer, got {seed!r}")
    if strength < 0.0 or strength > 1.0:
        raise ValueError(f"physics DR strength must be in [0, 1], got {strength}")
    strength = float(strength)
    cfg.phys_dr_seed = int(seed)
    cfg.phys_dr_strength = strength

    robot = cfg.env.scene.entities.robot
    declared = list(robot.get("geom_names") or [])
    geoms = roller_geom_names()
    robot.geom_names = declared + [name for name in geoms if name not in declared]

    events = cfg.env.events
    events.dr_base_mass = _event(
        "unilab.envs.mdp.randomize_rigid_body_mass",
        {
            "asset_cfg": _asset("robot", body_names="base"),
            "mass_distribution_params": _band(MASS_FRACTION, strength),
            "operation": "scale",
            "recompute_inertia": False,
        },
    )
    events.dr_ball_mass = _event(
        "unilab.envs.mdp.randomize_rigid_body_mass",
        {
            "asset_cfg": _asset("ball", body_names="ball"),
            "mass_distribution_params": _band(MASS_FRACTION, strength),
            "operation": "scale",
            "recompute_inertia": False,
        },
    )
    events.dr_wheel_friction = _event(
        "unilab.envs.mdp.geom_friction",
        {
            "asset_cfg": _asset("robot", geom_names=ROLLER_GEOM_PATTERN),
            "ranges": _band(FRICTION_FRACTION, strength),
            "operation": "scale",
            "shared_random": True,
        },
    )
    events.dr_wheel_damping = _event(
        "va_sim.dr_phys.JointDamping",
        {
            "asset_cfg": _asset("robot", joint_names=list(WHEEL_JOINTS)),
            "ranges": _band(JOINT_FRACTION, strength),
            "operation": "scale",
            "shared_random": True,
        },
    )
    events.dr_wheel_frictionloss = _event(
        "va_sim.dr_phys.JointFrictionloss",
        {
            "asset_cfg": _asset("robot", joint_names=list(WHEEL_JOINTS)),
            "ranges": _band(JOINT_FRACTION, strength),
            "operation": "scale",
            "shared_random": True,
        },
    )
    # dr_pd_gains removed: pd_gains rewrites the drive gains from the
    # declared defaults (bind_actuator_gain_write), not the current model
    # values -- it corrupts the actuation even at strength 0 (measured:
    # teacher 1/8 with only this term at strength 0). Mass/friction/damping
    # randomisation above is unaffected.
