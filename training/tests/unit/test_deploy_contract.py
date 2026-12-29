"""Behavioural tests for the schema-2 contract's additive `units` block.

Model-free per the tests/unit guard: a stub env carries exactly what
build_contract reads, so no MJX model is built. Pins the JSON outputs:
roundtrip, simple unit strings, ordered command units, action/env_factors/
proprio segments, and that a component with no unit fails the export.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from wojtek_rl import robots
from wojtek_rl.deploy_contract import build_contract

BOX = {
    "vx": (-0.6, 0.6),
    "vy": (-0.4, 0.4),
    "wz": (-0.7, 0.7),
    "height": (0.09, 0.17),
}
ACTOR = ["gyro", "gravity", "joint_pos", "joint_vel", "last_act", "command"]


class _Cfg(dict):
    """Config double: attribute access plus .get(), like config_dict.create."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)


class _Model:
    nu = 12
    actuator_gainprm = np.tile([40.0, 0.0, 0.0], (12, 1))
    actuator_biasprm = np.tile([0.0, 0.0, -2.0], (12, 1))
    actuator_forcerange = np.tile([-30.0, 30.0], (12, 1))

    def actuator(self, i):
        return SimpleNamespace(name=f"joint_{i}")


class _StubEnv:
    """Everything build_contract reads off a WojtekJoystick env."""

    def __init__(self, actor=ACTOR, *, robot=robots.WOJTEK, tau_ff=False,
                 history=0, envf_width=44):
        self._catalog = {
            "gyro": np.zeros(3, np.float32),
            "gravity": np.zeros(3, np.float32),
            "joint_pos": np.zeros(12, np.float32),
            "joint_vel": np.zeros(12, np.float32),
            "last_act": np.zeros(12, np.float32),
            "command": np.zeros(4, np.float32),
            "phase": np.zeros(8, np.float32),
            "base_height": np.zeros(1, np.float32),
            "foot_contact": np.zeros(4, np.float32),
            "env_factors": np.zeros(envf_width, np.float32),
        }
        if history:
            self._catalog["proprio_history"] = np.zeros(36 * history, np.float32)
        self.actor_obs_names = list(actor)
        self._config = _Cfg(
            command=_Cfg(BOX), action_scale=0.5, action_filter=0.5,
            ctrl_dt=0.02, tau_ff=_Cfg(enable=tau_ff, scale=0.4),
        )
        self._robot = robot
        self._tau_ff_enabled = tau_ff
        self.action_size = 24 if tau_ff else 12
        self.mj_model = _Model()
        self._foot_geom_ids = np.arange(4)
        self._home_ctrl = np.zeros(12, np.float32)
        self._target_lo = -np.ones(12, np.float32)
        self._target_hi = np.ones(12, np.float32)
        self._ctrlrange = np.stack([-2 * np.ones(12), 2 * np.ones(12)], axis=1)

    def reset(self, key):
        return SimpleNamespace(data=None, info={})

    def _obs_catalog(self, data, info):
        return self._catalog

    def _height_ctrl(self, height):
        return np.full(12, float(height), np.float32)


def _contract(env, env_config=None):
    run = {
        "run_name": "unit_stub",
        "task": "joystick",
        "env_config": env_config or {"command": dict(BOX)},
    }
    return build_contract(env, run)


def test_units_roundtrip_and_additivity():
    meta = _contract(_StubEnv())
    assert meta["schema_version"] == 2
    assert "units" in meta
    assert list(meta)[-1] == "units"
    assert json.loads(json.dumps(meta)) == meta


def test_obs_units_are_unit_strings():
    units = _contract(_StubEnv())["units"]["obs"]
    assert units == {
        "gyro": "rad/s",
        "gravity": "dimensionless",
        "joint_pos": "rad",
        "joint_vel": "rad/s",
        "last_act": "dimensionless",
        "command": ["m/s", "m/s", "rad/s", "m"],
    }


def test_command_descriptor_appears_once_with_bounds_and_fill():
    meta = _contract(_StubEnv())
    cmd = meta["units"]["command"]
    assert cmd["components"] == [
        {"key": "vx", "name": "forward", "unit": "m/s"},
        {"key": "vy", "name": "lateral", "unit": "m/s"},
        {"key": "wz", "name": "yaw_rate", "unit": "rad/s"},
        {"key": "height", "name": "standing_height", "unit": "m"},
    ]
    order = [c["unit"] for c in cmd["components"]]
    assert cmd["command_low"] == order == meta["units"]["obs"]["command"]
    assert cmd["command_high"] == order
    assert cmd["command_fill"] == order[3:] == ["m"]
    assert len(cmd["command_fill"]) == len(meta["command_fill"])


def test_action_segments_12_and_24():
    plain = _contract(_StubEnv())
    assert plain["units"]["actions"]["segments"] == [
        {"name": "position", "width": 12, "unit": "dimensionless"}
    ]
    tau = _contract(
        _StubEnv(tau_ff=True),
        {"command": dict(BOX), "tau_ff": {"enable": True, "scale": 0.4}},
    )
    assert json.loads(json.dumps(tau)) == tau
    assert tau["action_size"] == 24
    assert tau["units"]["actions"]["segments"] == [
        {"name": "position", "width": 12, "unit": "dimensionless"},
        {"name": "torque", "width": 12, "unit": "dimensionless"},
    ]
    assert tau["units"]["tau_ff"] == {"scale": "N*m"}
    assert tau["units"]["pd"] == {
        "kp": "N*m/rad", "kd": "N*m*s/rad", "max_torque": "N*m",
    }
    assert tau["units"]["timing"] == {"ctrl_dt": "s"}


def test_env_factors_end_in_metres_not_broad_dimensionless():
    actor = ACTOR + ["env_factors"]
    meta = _contract(_StubEnv(actor=actor))
    segments = meta["units"]["obs"]["env_factors"]["segments"]
    assert [s["name"] for s in segments] == [
        "foot_friction", "gain_ratio", "kd_ratio", "force_ratio",
        "mass_ratio", "ipos_offset",
    ]
    assert segments[-1] == {"name": "ipos_offset", "width": 3, "unit": "m"}
    assert all(s["unit"] == "dimensionless" for s in segments[:-1])
    assert sum(s["width"] for s in segments) == 44


def test_env_factors_width_mismatch_fails():
    actor = ACTOR + ["env_factors"]
    with pytest.raises(ValueError, match="env_factors"):
        _contract(_StubEnv(actor=actor, envf_width=43))


def test_proprio_history_segments():
    actor = ["proprio_history"] + ACTOR
    meta = _contract(_StubEnv(actor=actor, history=3))
    ph = meta["units"]["obs"]["proprio_history"]
    assert ph["frames"] == 3
    assert ph["segments"] == [
        {"name": "joint_pos", "width": 12, "unit": "rad"},
        {"name": "joint_vel", "width": 12, "unit": "rad/s"},
        {"name": "last_act", "width": 12, "unit": "dimensionless"},
    ]


def test_variant_and_measured_height_tables():
    meta = _contract(_StubEnv())
    assert meta["units"]["height_table"] == {"heights": "m", "dsecond": "rad"}
    variant = _contract(
        _StubEnv(robot=robots.LEGS_V627), {"command": dict(BOX)}
    )
    ht = variant["units"]["height_table"]
    assert set(ht) == set(variant["height_table"])
    assert ht == {
        "heights": "m", "dsecond": "rad", "dthird": "rad",
        "leg_sign": "dimensionless",
    }
    assert json.loads(json.dumps(variant)) == variant


def test_unknown_component_fails_no_silent_default():
    env = _StubEnv(actor=ACTOR + ["lidar"])
    env._catalog["lidar"] = np.zeros(4, np.float32)
    with pytest.raises(ValueError, match="lidar"):
        _contract(env)


def test_phase_policy_still_blocked():
    with pytest.raises(NotImplementedError, match="phase"):
        _contract(_StubEnv(actor=ACTOR + ["phase"]))
