"""Build the deployment contract (policy_meta.json, schema 2) from a live env.

The contract is everything the ROS runtime needs to run a policy, as
RESOLVED numbers -- final 12-vectors computed by the same env instance that
defined training, never recipes for the deploy side to re-derive. The
runtime (ros/src/wojtek_policy/wojtek_policy/policy.py) is a plain
interpreter of this file:

  obs = concat(obs_layout components)
  filt = action_filter * filt + (1 - action_filter) * tanh_mlp(obs)
  motor_targets = clip(anchor_ctrl + filt * action_scale,
                       target_low, target_high)

The one exception is the live standing height: when the command box trains
a real height range (4th dim, low < high), the stance anchor is a function
of the commanded height and cannot be a single resolved vector. The
contract then ships ctrl_low/ctrl_high and the runtime re-anchors with its
copy of the env's measured height table (policy.py height_anchor).

Every env-config key must be classified below as either CONSUMED (it shapes
a contract field) or TRAINING_ONLY (provably irrelevant to deployment).
build_contract() refuses to export when it meets a key it does not know --
that error is the point: a new env option with deploy implications must be
added here (and, if needed, to the runtime) before a policy trained with it
can ship.

The contract also carries an additive "units" block: for every number in
it, a simple machine-readable unit string ("rad", "N*m", "dimensionless",
...) or, for mixed vectors, ordered {name, width, unit} segments. A policy
consumer holding only policy_meta.json and policy.npz can interpret the
numbers from it; what each field means is documented in
training/docs/policy-lifecycle.md, not in the payload. Additive means
schema_version stays 2, no existing key changes, older readers ignore the
block and its absence marks a pre-units export. Units are taken from the
actual catalog definitions (base.py / env.py); an actor component with no
unit defined here is a hard export error -- no silent defaults.
"""

import numpy as np

from wojtek_rl import robots

SCHEMA_VERSION = 2

# Past the knee (third-joint) singularity the four-bar can snap through and
# break the linkage; the runtime's clamp_knee safety option clips there.
# The stock robot's value; the contract carries the env's own robot's.
KNEE_SINGULARITY = robots.WOJTEK.knee_singularity

# Keys whose values become contract fields (directly or via the env's
# resolved state: model customization, target bounds, anchor).
CONSUMED_KEYS = {
    # Which legs the policy drives: exported as "robot", and it decides the
    # model every other resolved field below is read from.
    "robot",
    "ctrl_dt",
    "action_scale",
    "action_filter",
    "abduction_ctrl_limit",
    "knee_target_max",
    "max_torque",
    "pd_kp",
    "pd_kd",
    "obs",
    "command",
    # Changes the env's height->anchor mapping (kinematic calibrated table
    # instead of the legacy static one); consumed via the exported
    # "height_table" field, which the runtime's height_anchor() prefers.
    "real_pose_ref",
    # Feed-forward torque head: doubles the action (12 targets + 12
    # torques) and adds a live torque channel the driver must apply on top
    # of the PD servo -- consumed via the exported "tau_ff" block
    # (enable + scale; rate_weight is a reward shaping detail). The sim
    # clamps the servo (max_torque) and the head (scale) SEPARATELY; the
    # drive-side torque limit must cover max_torque + scale so the sum is
    # never truncated below the trained envelope.
    "tau_ff",
}

# Keys that shape training only: physics stepping, randomization, episode
# structure, rewards. Nothing here changes what the robot must do with the
# exported network at 50 Hz. Latency/encoder/action_delay model real-world
# imperfections during training; the real robot has the real thing.
TRAINING_ONLY_KEYS = {
    "sim",
    "sim_dt",
    "episode_length",
    "obs_noise",
    "push",
    "latency",
    "encoder",
    "action_delay",
    "fall",
    "gait",
    "reward",
    # Mirror augmentation: env-internal frame flip during training only;
    # the deployed policy always receives real observations.
    "symmetry",
    # Terrain shapes the training scene, spawn, and curriculum only; it leaves
    # the observation layout unchanged (no world position/heading reaches the
    # actor), so nothing about it changes what the robot does with the policy.
    "terrain",
    # Scan grid geometry, camera masking and sensor corruption model the
    # training-time depth sensor. When a policy observes the scan, the
    # component it must be fed is named in the exported obs_layout, which is
    # what the runtime reads; none of the keys here reach the control loop.
    "height_scan",
    # CaT-style early termination for episodes that ignore their command: a
    # PPO training signal (future value zero), no reward term, nothing in the
    # control loop. The robot has no episodes to cut.
    "no_progress",
}

# Sub-keys of `command` that define the trained command box (contract) vs
# the sampling curriculum (training only). One entry per command dimension,
# in vector order: the config key, the physical name of the component and
# its unit in the command obs, in command_low/-high and in command_fill.
COMMAND_COMPONENTS = (
    ("vx", "forward", "m/s"),
    ("vy", "lateral", "m/s"),
    ("wz", "yaw_rate", "rad/s"),
    ("height", "standing_height", "m"),
)
COMMAND_BOX_KEYS = tuple(k for k, _, _ in COMMAND_COMPONENTS)
COMMAND_TRAINING_KEYS = {
    "resample_steps",
    "zero_prob",
    "pure_wz_prob",
    "pure_vy_prob",
    # Arc curriculum: redraws vx within the trained box for a fraction of
    # samples; changes what is practiced, not the command box itself.
    "arc_prob",
    "arc_vx",
    # Slow/fast clean-walk curricula: same family as arc — practice
    # emphasis within the trained box (see product-tracking coverage
    # lesson, 2026-07-27), no contract impact.
    "pure_slow_prob",
    "slow_vx",
    "pure_fast_prob",
    "fast_vx",
    # Backward curriculum (terrain family, run three): clean backward
    # commands drawn within the trained box's negative vx range.
    "pure_back_prob",
    "back_vx",
    # v4.2 tile-aware draw probabilities: reweights which commands terrain
    # rows practice, all inside the trained box.
    "terrain_bias",
    # v4.4 sticky flat spins: restores a drawn spin after the overwrite
    # chain on flat rows -- pure sampling emphasis, box untouched.
    "pure_wz_sticky",
}


# Unit of each uniform observation component, from its definition in
# base.WojtekEnv._obs_catalog / WojtekJoystickEnv._obs_catalog (env.py).
# "dimensionless" marks normalized signals: unit vectors (gravity), raw
# tanh outputs (last_act), 0/1 indicators (foot_contact), friction
# coefficients, trigonometric pairs (phase). Mixed vectors are NOT here:
# "command", "proprio_history" and "env_factors" get per-element or
# segment descriptions from _component_units. An actor component missing
# from both fails the export -- no silent defaults.
OBS_UNITS = {
    "gyro": "rad/s",             # angular-velocity sensor
    "gravity": "dimensionless",  # unit vector in the base frame
    "joint_pos": "rad",          # qpos - home_ctrl (+ encoder offset)
    "joint_vel": "rad/s",
    "last_act": "dimensionless",  # raw action, always the 12 position dims
    "phase": "dimensionless",     # cos/sin gait clock; export still blocked
    "linvel": "m/s",
    "base_height": "m",
    "actuator_force": "N*m",
    "foot_contact": "dimensionless",
    "foot_friction": "dimensionless",
    "height_scan": "m",          # terrain height above the scan reference
    "height_scan_clean": "m",
}

# proprio_history frame: joint_pos + joint_vel + last_act, oldest frame
# first (env.py _get_obs). Widths are read from the live catalog.
_PROPRIO_SLOTS = ("joint_pos", "joint_vel", "last_act")

# env_factors segments, in base.py concatenation order: nominal ratios
# (dimensionless) ending with 3 body-CoM position offsets in metres.
def _envf_segments(nu: int, n_foot: int):
    return [
        {"name": n, "width": w, "unit": u}
        for n, w, u in (
            ("foot_friction", n_foot, "dimensionless"),
            ("gain_ratio", nu, "dimensionless"),
            ("kd_ratio", nu, "dimensionless"),
            ("force_ratio", nu, "dimensionless"),
            ("mass_ratio", 1, "dimensionless"),
            ("ipos_offset", 3, "m"),
        )
    ]


def _component_units(name: str, width: int, catalog: dict, nu: int, n_foot: int):
    """Units for one actor observation component of the given width: a
    unit string, an element-ordered unit list (command), or ordered
    {name, width, unit} segments (proprio_history, env_factors). Unknown
    components raise -- the contract must not guess."""
    if name == "command":
        if width != len(COMMAND_COMPONENTS):
            raise ValueError(
                f"command obs width {width} != {len(COMMAND_COMPONENTS)} "
                "command components defined by COMMAND_COMPONENTS"
            )
        return [unit for _, _, unit in COMMAND_COMPONENTS]
    if name == "proprio_history":
        widths = [int(np.asarray(catalog[s]).shape[0]) for s in _PROPRIO_SLOTS]
        frame = sum(widths)
        if frame <= 0 or width % frame:
            raise ValueError(
                f"proprio_history width {width} is not a whole number of "
                f"{frame}-wide joint_pos+joint_vel+last_act frames"
            )
        return {
            "frames": width // frame,
            "segments": [
                {"name": s, "width": w, "unit": OBS_UNITS[s]}
                for s, w in zip(_PROPRIO_SLOTS, widths)
            ],
        }
    if name == "env_factors":
        segments = _envf_segments(nu, n_foot)
        if width != sum(s["width"] for s in segments):
            raise ValueError(
                f"env_factors width {width} != the catalog segment widths "
                f"{[s['width'] for s in segments]} -- base.py's "
                "_obs_catalog concatenation changed"
            )
        return {"segments": segments}
    if name not in OBS_UNITS:
        raise ValueError(
            f"observation component {name!r} has no unit definition in "
            "wojtek_rl/deploy_contract.py (OBS_UNITS / _component_units) "
            "-- add its unit from the catalog definition before exporting; "
            "the contract ships no silent default"
        )
    return OBS_UNITS[name]


def check_config_covered(env_config: dict) -> None:
    """Fail export when env_config has a key this module has not classified."""
    unknown = set(env_config) - CONSUMED_KEYS - TRAINING_ONLY_KEYS
    if unknown:
        raise ValueError(
            f"env config key(s) {sorted(unknown)} are not classified in "
            "wojtek_rl/deploy_contract.py -- decide whether they affect "
            "deployment (add a contract field + runtime support) or not "
            "(add to TRAINING_ONLY_KEYS) before exporting"
        )
    cmd = env_config.get("command", {})
    unknown_cmd = set(cmd) - set(COMMAND_BOX_KEYS) - COMMAND_TRAINING_KEYS
    if unknown_cmd:
        raise ValueError(
            f"command config key(s) {sorted(unknown_cmd)} are not classified "
            "in wojtek_rl/deploy_contract.py (COMMAND_BOX_KEYS / "
            "COMMAND_TRAINING_KEYS)"
        )


def build_contract(env, run: dict, checkpoint: str = "") -> dict:
    """Schema-2 policy_meta dict for a WojtekJoystick env instance.

    `env` must be built with the run's env_config so its resolved state
    (customized model, target bounds, anchor) IS the training-time state.
    `run` is the parsed run.json (run_name, task, env_config).
    """
    import jax

    env_config = run.get("env_config", {})
    check_config_covered(env_config)

    task = run.get("task", "joystick")
    if task != "joystick":
        raise NotImplementedError(
            f"deploy contract is defined for the joystick task only, got "
            f"'{task}' -- the ROS runtime has no target pipeline for it"
        )

    # One reset gives a real catalog to read component widths from; no
    # physics stepping beyond mjx.forward.
    state = env.reset(jax.random.PRNGKey(0))
    catalog = env._obs_catalog(state.data, state.info)
    names = env.actor_obs_names
    layout = [(n, int(np.asarray(catalog[n]).shape[0])) for n in names]

    unsupported = [n for n, _ in layout if n == "phase"]
    if unsupported:
        raise NotImplementedError(
            "this policy observes the gait clock ('phase'); the deploy "
            "runtime has no faithful implementation of the speed-blended "
            "walk/trot clock -- extend the contract and the runtime before "
            "exporting a phase-observing policy"
        )

    c = env._config.command
    box = [tuple(getattr(c, k)) for k in COMMAND_BOX_KEYS]
    command_low = [float(lo) for lo, _ in box]
    command_high = [float(hi) for _, hi in box]
    cmd_width = dict(layout).get("command", 0)
    if cmd_width != len(box):
        raise ValueError(
            f"command obs width {cmd_width} != command box dims {len(box)} "
            "-- COMMAND_BOX_KEYS is out of sync with _sample_command"
        )
    # Dims beyond (vx, vy, wz) have no /cmd_vel source on the robot; the
    # runtime fills them with the training box midpoint (for a pinned
    # height range, that IS the trained height).
    command_fill = [
        (lo + hi) / 2.0 for lo, hi in box[3:]
    ]

    fill_height = command_fill[0]
    anchor = np.asarray(env._height_ctrl(fill_height), np.float32)

    # The height->dsecond mapping the env actually anchored with, so the
    # runtime re-anchors live-height commands with the SAME table. With
    # real_pose_ref the env measures a kinematic table at construction
    # (gains-invariant, truncated at the reachable peak) that differs from
    # the legacy static HEIGHT_TABLE by the calibration sag — a runtime
    # holding only the legacy copy would compute wrong anchors for such
    # policies (policy.py height_anchor prefers this field when present).
    if env._config.get("real_pose_ref", False):
        height_table = {
            "heights": np.asarray(env._anchor_heights, np.float32).tolist(),
            "dsecond": np.asarray(env._anchor_dsecond, np.float32).tolist(),
        }
        dthird = np.asarray(env._anchor_dthird, np.float32).tolist()
    else:
        height_table = {
            "heights": list(env._robot.height_table),
            "dsecond": list(env._robot.dsecond_table),
        }
        dthird = list(env._robot.dthird_table)
    # The stock legs move the third joint twice as far as the second, which
    # is what a runtime assumes when the table says nothing else, so the
    # stock contract stays as it always was. Other legs spell it out.
    if env._robot.name != robots.WOJTEK.name:
        height_table["dthird"] = dthird
        height_table["leg_sign"] = list(env._robot.leg_sign)

    scale = np.asarray(env._config.action_scale, np.float32)
    if scale.ndim == 0:
        scale = np.full(12, float(scale), np.float32)
    elif scale.size == 3:
        scale = np.tile(scale, 4)

    m = env.mj_model
    kp = float(m.actuator_gainprm[0, 0])
    kd = float(-m.actuator_biasprm[0, 2])

    # Additive, machine-readable units block (see the module docstring):
    # simple unit strings, ordered segments for mixed vectors, no prose --
    # meanings are documented in training/docs/policy-lifecycle.md.
    tau_ff_enabled = bool(getattr(env, "_tau_ff_enabled", False))
    n_joints = int(m.nu)
    command_units = [unit for _, _, unit in COMMAND_COMPONENTS]
    action_segments = [
        {"name": "position", "width": n_joints, "unit": "dimensionless"}
    ]
    if tau_ff_enabled:
        action_segments.append(
            {"name": "torque", "width": n_joints, "unit": "dimensionless"}
        )
    units = {
        "obs": {
            n: _component_units(n, w, catalog, n_joints, len(env._foot_geom_ids))
            for n, w in layout
        },
        # All twelve actuators are position drives on joint axes.
        "joints": {
            "home_ctrl": "rad",
            "anchor_ctrl": "rad",
            "action_scale": "rad",
            "target_low": "rad",
            "target_high": "rad",
            "ctrl_low": "rad",
            "ctrl_high": "rad",
            "knee_singularity": "rad",
        },
        "actions": {
            "segments": action_segments,
            "action_filter": "dimensionless",
        },
        # The single command descriptor: components in vector order, with
        # the same ordered units for the box bounds and the fill.
        "command": {
            "components": [
                {"key": k, "name": n, "unit": u}
                for k, n, u in COMMAND_COMPONENTS
            ],
            "command_low": list(command_units),
            "command_high": list(command_units),
            "command_fill": command_units[3:],
        },
        "height_table": {
            key: unit
            for key, unit in (
                ("heights", "m"),
                ("dsecond", "rad"),
                ("dthird", "rad"),
                ("leg_sign", "dimensionless"),
            )
            if key in height_table
        },
        "timing": {"ctrl_dt": "s"},
        "pd": {"kp": "N*m/rad", "kd": "N*m*s/rad", "max_torque": "N*m"},
        "tau_ff": {"scale": "N*m"},
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "run_name": run["run_name"],
        "checkpoint": str(checkpoint),
        "task": task,
        "robot": env._robot.name,
        "obs_size": int(sum(w for _, w in layout)),
        "action_size": int(env.action_size),
        "obs_layout": [f"{n}:{w}" for n, w in layout],
        "actuator_names": [m.actuator(i).name for i in range(m.nu)],
        "home_ctrl": np.asarray(env._home_ctrl, np.float32).tolist(),
        "anchor_ctrl": anchor.tolist(),
        "action_scale": scale.tolist(),
        "target_low": np.asarray(env._target_lo, np.float32).tolist(),
        "target_high": np.asarray(env._target_hi, np.float32).tolist(),
        # The customized model's ctrlrange (what _height_ctrl clips to).
        # Live-height contracts need it: the runtime re-derives the stance
        # anchor from the commanded height and must clip exactly as the
        # training env did -- to this range, not the narrower target bounds.
        "ctrl_low": np.asarray(env._ctrlrange[:, 0], np.float32).tolist(),
        "ctrl_high": np.asarray(env._ctrlrange[:, 1], np.float32).tolist(),
        "command_low": command_low,
        "command_high": command_high,
        "command_fill": [float(v) for v in command_fill],
        "height_table": height_table,
        "action_filter": float(env._config.action_filter),
        "ctrl_dt": float(env._config.ctrl_dt),
        # null on legs that have no such angle; the runtime then refuses
        # its clamp_knee option instead of clipping at a made-up number.
        "knee_singularity": env._robot.knee_singularity,
        # Informational: the PD servo config the policy trained against.
        # The real driver (wojtek_real.urdf.xacro kp/kd, launch max_torque)
        # must match; the policy node logs these at load.
        "pd": {
            "kp": kp,
            "kd": kd,
            "max_torque": float(m.actuator_forcerange[0, 1]),
        },
        # Feed-forward torque head. Enabled, action_size is 24 and the
        # runtime must apply tau_ff = clip(scale * act[12:], +-scale) N*m
        # on top of the PD servo (MD80 impedance-mode torque_ff), clamped
        # separately from the servo's max_torque.
        "tau_ff": {
            "enable": tau_ff_enabled,
            "scale": float(
                env._config.tau_ff.scale if tau_ff_enabled else 0.0
            ),
        },
        # Additive; absent on pre-units schema-2 exports (see docstring).
        "units": units,
    }
