"""Regression tests for the schema-2 deploy contract's additive `units` block.

Model-free per the tests/unit guard (test_suite_split.py): a stub env carries
exactly what build_contract reads -- an observation catalog, the resolved
command box, fake resolved vectors and a fake mj_model -- so no MJX model is
built or stepped. This pins that `units` is additive (prior keys, values and
ordering untouched), JSON round-trips, names every actual observation with
its unit (including dimensionless ones, the ordered command components and
the bounds/fill units), describes the 12/24-vector actions, height tables,
torque head, PD and timing -- and that an actor component with no unit
definition fails the export instead of getting a silent default.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from wojtek_rl import robots
from wojtek_rl.deploy_contract import (
    COMMAND_BOX_KEYS,
    COMMAND_COMPONENTS,
    OBS_UNITS,
    build_contract,
)

# The schema-2 field order as it was before the units block existed. The
# units block must append itself and leave this list untouched.
PRE_UNITS_KEY_ORDER = [
    "schema_version",
    "run_name",
    "checkpoint",
    "task",
    "robot",
    "obs_size",
    "action_size",
    "obs_layout",
    "actuator_names",
    "home_ctrl",
    "anchor_ctrl",
    "action_scale",
    "target_low",
    "target_high",
    "ctrl_low",
    "ctrl_high",
    "command_low",
    "command_high",
    "command_fill",
    "height_table",
    "action_filter",
    "ctrl_dt",
    "knee_singularity",
    "pd",
    "tau_ff",
]

BOX = {
    "vx": (-0.6, 0.6),
    "vy": (-0.4, 0.4),
    "wz": (-0.7, 0.7),
    "height": (0.09, 0.17),
}


class _Cfg(dict):
    """Config double: attribute access plus .get(), like config_dict.create."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)


class _Actuator:
    def __init__(self, i):
        self.name = f"leg{i // 3}_joint{i % 3 + 1}"


class _Model:
    """Fake mj_model: position drives, kp=40, kd=2, +-30 N*m forcerange."""

    def __init__(self, nu=12):
        self.nu = nu
        self.actuator_gainprm = np.tile([40.0, 0.0, 0.0], (nu, 1))
        self.actuator_biasprm = np.tile([0.0, 0.0, -2.0], (nu, 1))
        self.actuator_forcerange = np.tile([-30.0, 30.0], (nu, 1))

    def actuator(self, i):
        return _Actuator(i)


class _StubEnv:
    """Everything build_contract reads off a WojtekJoystick env."""

    def __init__(
        self,
        actor=None,
        *,
        real_pose_ref=False,
        tau_ff=False,
        history=0,
        robot=robots.WOJTEK,
        action_scale=0.5,
    ):
        catalog = {
            "gyro": np.zeros(3, np.float32),
            "gravity": np.zeros(3, np.float32),
            "joint_pos": np.zeros(12, np.float32),
            "joint_vel": np.zeros(12, np.float32),
            "last_act": np.zeros(12, np.float32),
            "command": np.zeros(4, np.float32),
            "phase": np.zeros(8, np.float32),
            "height_scan": np.zeros(16, np.float32),
            "height_scan_clean": np.zeros(16, np.float32),
            "base_height": np.zeros(1, np.float32),
            "linvel": np.zeros(3, np.float32),
            "actuator_force": np.zeros(12, np.float32),
            "foot_friction": np.zeros(2, np.float32),
            "env_factors": np.zeros(44, np.float32),
            "foot_contact": np.zeros(4, np.float32),
        }
        if history:
            catalog["proprio_history"] = np.zeros(36 * history, np.float32)
        self._catalog = catalog
        self.actor_obs_names = list(actor or [
            "gyro", "gravity", "joint_pos", "joint_vel", "last_act", "command",
        ])
        self._config = _Cfg(
            command=_Cfg(BOX),
            action_scale=action_scale,
            action_filter=0.5,
            ctrl_dt=0.02,
            tau_ff=_Cfg(enable=tau_ff, scale=0.4),
        )
        if real_pose_ref:
            self._config["real_pose_ref"] = True
        self._real_pose_ref = real_pose_ref
        self._robot = robot
        self._tau_ff_enabled = tau_ff
        self.action_size = 24 if tau_ff else 12
        self.mj_model = _Model()
        self._home_ctrl = np.full(12, 0.1, np.float32)
        self._target_lo = np.full(12, -1.0, np.float32)
        self._target_hi = np.full(12, 1.5, np.float32)
        self._ctrlrange = np.stack(
            [np.full(12, -2.0, np.float32), np.full(12, 2.0, np.float32)], axis=1
        )
        self._anchor_heights = [0.09, 0.13, 0.17]
        self._anchor_dsecond = [-0.2, 0.0, 0.2]
        self._anchor_dthird = [-0.4, 0.0, 0.4]

    def reset(self, key):
        return SimpleNamespace(data=None, info={})

    def _obs_catalog(self, data, info):
        return self._catalog

    def _height_ctrl(self, height):
        return np.full(12, float(height), np.float32)


def _run(env_config=None):
    return {
        "run_name": "unit_stub",
        "task": "joystick",
        "env_config": env_config or {"command": dict(BOX)},
    }


def test_command_box_keys_preserved():
    # Deriving COMMAND_BOX_KEYS from COMMAND_COMPONENTS must not have moved
    # or renamed a single config key.
    assert COMMAND_BOX_KEYS == ("vx", "vy", "wz", "height")
    assert [k for k, _, _ in COMMAND_COMPONENTS] == list(COMMAND_BOX_KEYS)


def test_units_block_is_additive_and_last():
    meta = build_contract(_StubEnv(), _run())
    assert meta["schema_version"] == 2
    assert list(meta)[-1] == "units"
    assert list(meta) == PRE_UNITS_KEY_ORDER + ["units"]


def test_json_roundtrip_preserves_every_field():
    meta = build_contract(_StubEnv(), _run())
    # json.dumps is the numpy-leak check; the compare is the value check.
    assert json.loads(json.dumps(meta)) == meta


def test_obs_units_name_every_actual_component():
    env = _StubEnv(
        actor=[
            "gyro", "gravity", "joint_pos", "joint_vel", "last_act",
            "command", "height_scan", "base_height", "foot_contact",
        ]
    )
    meta = build_contract(env, _run())
    units = meta["units"]["obs"]
    layout_names = [e.split(":")[0] for e in meta["obs_layout"]]
    assert list(units) == layout_names
    # Uniform components carry their unit string; dimensionless values are
    # explicitly labelled, not left blank.
    assert units["gyro"] == "rad/s"
    assert units["gravity"] == "dimensionless"
    assert units["joint_pos"] == "rad"
    assert units["joint_vel"] == "rad/s"
    assert units["last_act"] == "dimensionless"
    assert units["height_scan"] == "m"
    assert units["base_height"] == "m"
    assert units["foot_contact"] == "dimensionless"


def test_command_obs_units_are_ordered_components():
    meta = build_contract(_StubEnv(), _run())
    assert meta["units"]["obs"]["command"] == [
        {"component": "forward", "key": "vx", "unit": "m/s"},
        {"component": "lateral", "key": "vy", "unit": "m/s"},
        {"component": "yaw_rate", "key": "wz", "unit": "rad/s"},
        {"component": "standing_height", "key": "height", "unit": "m"},
    ]


def test_command_bounds_and_fill_units_follow_the_obs_order():
    meta = build_contract(_StubEnv(), _run())
    cu = meta["units"]["command"]
    order = [c["unit"] for c in meta["units"]["obs"]["command"]]
    assert cu["command_low"] == order
    assert cu["command_high"] == order
    assert len(cu["command_low"]) == len(meta["command_low"])
    assert len(cu["command_high"]) == len(meta["command_high"])
    # command_fill covers the dims past (vx, vy, wz): the height, in m.
    assert cu["command_fill"] == ["m"]
    assert len(cu["command_fill"]) == len(meta["command_fill"])


def test_proprio_history_units_describe_frames_and_slots():
    env = _StubEnv(
        actor=[
            "proprio_history", "gyro", "gravity", "joint_pos", "joint_vel",
            "last_act", "command",
        ],
        history=3,
    )
    meta = build_contract(env, _run())
    ph = meta["units"]["obs"]["proprio_history"]
    assert ph["mixed"] is True
    assert ph["frames"] == 3
    assert "oldest" in ph["frame_order"]
    assert [s["component"] for s in ph["slots"]] == [
        "joint_pos", "joint_vel", "last_act",
    ]
    assert [s["unit"] for s in ph["slots"]] == ["rad", "rad/s", "dimensionless"]
    assert sum(s["width"] for s in ph["slots"]) * ph["frames"] == 36 * 3


def test_actions_units_for_12_and_24_component_vectors():
    plain = build_contract(_StubEnv(), _run())
    assert plain["action_size"] == 12
    assert "dimensionless" in plain["units"]["actions"]["normalized"]
    assert "absent" in plain["units"]["actions"]["tau_ff_torque"]

    tau = _StubEnv(tau_ff=True)
    run = _run({"command": dict(BOX), "tau_ff": {"enable": True, "scale": 0.4}})
    meta = build_contract(tau, run)
    assert meta["action_size"] == 24
    assert meta["tau_ff"] == {"enable": True, "scale": 0.4}
    assert "components 12..23" in meta["units"]["actions"]["tau_ff_torque"]
    assert "N*m" in meta["units"]["actions"]["tau_ff_torque"]
    assert meta["units"]["tau_ff"]["scale"] == "N*m per unit of normalized torque action"


def test_joint_target_anchor_scale_and_bounds_are_radians():
    meta = build_contract(_StubEnv(), _run())
    joints = meta["units"]["joints"]
    for field in ("home_ctrl", "anchor_ctrl", "target_low", "target_high",
                  "ctrl_low", "ctrl_high", "knee_singularity"):
        assert joints[field] == "rad"
    assert "rad" in joints["action_scale"]
    assert len(meta["action_scale"]) == 12


def test_height_table_units_for_stock_variant_and_measured_tables():
    stock = build_contract(_StubEnv(), _run())
    assert stock["units"]["height_table"] == {"heights": "m", "dsecond": "rad"}

    variant = _StubEnv(robot=robots.LEGS_V627)
    meta = build_contract(
        variant, _run({"command": dict(BOX), "robot": "legs_v627"})
    )
    assert meta["robot"] == "legs_v627"
    ht = meta["units"]["height_table"]
    assert ht["dthird"] == "rad"
    assert ht["leg_sign"].startswith("dimensionless")
    assert set(ht) == set(meta["height_table"])
    assert meta["knee_singularity"] is None
    assert json.loads(json.dumps(meta)) == meta

    measured = _StubEnv(real_pose_ref=True)
    meta = build_contract(
        measured, _run({"command": dict(BOX), "real_pose_ref": True})
    )
    assert meta["height_table"]["heights"] == pytest.approx(
        np.float32(measured._anchor_heights).tolist()
    )
    assert meta["units"]["height_table"] == {"heights": "m", "dsecond": "rad"}


def test_pd_and_timing_units():
    meta = build_contract(_StubEnv(), _run())
    assert meta["units"]["pd"] == {
        "kp": "N*m/rad",
        "kd": "N*m*s/rad",
        "max_torque": "N*m",
    }
    assert meta["pd"] == {"kp": 40.0, "kd": 2.0, "max_torque": 30.0}
    assert meta["units"]["timing"]["ctrl_dt"] == "s"
    assert "dimensionless" in meta["units"]["actions"]["action_filter"]


def test_unknown_actor_component_fails_without_a_silent_default():
    env = _StubEnv(
        actor=[
            "gyro", "gravity", "joint_pos", "joint_vel", "last_act",
            "command", "lidar",
        ]
    )
    env._catalog["lidar"] = np.zeros(4, np.float32)
    with pytest.raises(ValueError, match="lidar"):
        build_contract(env, _run())


def test_phase_observing_policy_still_blocked_before_units():
    env = _StubEnv(
        actor=[
            "gyro", "gravity", "joint_pos", "joint_vel", "last_act",
            "command", "phase",
        ]
    )
    with pytest.raises(NotImplementedError, match="phase"):
        build_contract(env, _run())


def test_proprio_history_width_must_be_whole_frames():
    env = _StubEnv(
        actor=[
            "proprio_history", "gyro", "gravity", "joint_pos", "joint_vel",
            "last_act", "command",
        ]
    )
    env._catalog["proprio_history"] = np.zeros(40, np.float32)
    with pytest.raises(ValueError, match="proprio_history"):
        build_contract(env, _run())


def test_obs_units_map_covers_the_catalog_names():
    # The set mirrors WojtekEnv._obs_catalog (base.py) plus the joystick
    # catalog additions (env.py); a renamed or new component without a unit
    # must fail these pins, not ship unlabelled.
    assert set(OBS_UNITS) == {
        "gyro", "gravity", "joint_pos", "joint_vel", "last_act", "phase",
        "linvel", "base_height", "actuator_force", "foot_contact",
        "foot_friction", "env_factors", "height_scan", "height_scan_clean",
    }
    assert set(OBS_UNITS.values()) <= {"rad", "rad/s", "m", "m/s", "N*m", "dimensionless"}
