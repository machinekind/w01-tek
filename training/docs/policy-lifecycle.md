# Evaluate, promote and restore a policy

A training checkpoint and a deployment artifact serve different purposes.
Checkpoints resume training and need the original network/configuration.
The deployment pair contains the NumPy weights and the robot contract:
`policy.npz` and `policy_meta.json`. Keep the pair together.

## Record a candidate

For each candidate, retain the code revision, source/generated model revision,
`uv.lock`, resolved configuration, seed, `run.json`, checkpoint and evaluation
results. For a physical run, also record robot revision, calibration, firmware,
effective service configuration and any gain/torque overrides. Generated runs
and credentials stay out of Git.

```bash
# Repository root; paths passed to run.sh are relative to training/.
./training/run.sh report --run runs/wojtek_candidate
./training/run.sh courses --run runs/wojtek_candidate
./training/run.sh eval --run runs/wojtek_candidate --x-vel 0.3
./training/run.sh export --run runs/wojtek_candidate
```

Compare against a named baseline with the same robot, scenarios, seeds and
evaluation settings. Review falls, velocity/height tracking, torque saturation,
impact proxies, power and turning/stopping behavior. Choose acceptance limits
before comparing candidates; the repository has no single release threshold
valid for every task and hardware revision. Preserve rejected results too.

## Test the exported pair in ROS simulation

Export into the store mounted by the ROS container:

```bash
./training/run.sh export --run runs/wojtek_candidate \
  --out ../ros/policies/local/wojtek_candidate
./ros/sim.sh --foxglove robot:=wojtek \
  policy:=/ros2_ws/policies/local/wojtek_candidate
```

For a `legs_v627` run, use `robot:=wojtek_v2`. The launch rejects a policy for
the wrong leg family. Follow the [simulation procedure](../../docs/simulation.md)
and [operator runbook](../../docs/operations.md): verify startup, zeroing,
stand/lie ramps, walking, command expiry and cancellation. A short pipeline
check may export successfully and still fall immediately; keep it in simulation.

The exported contract carries gains, torque cap, limits, observation layout,
control timing and robot identity, and — since schema 2's additive `units`
block — the physical unit of every number in it. The launch reads these values.
A manual override changes the plant the policy sees, so record and evaluate it
explicitly. Do not edit weights or metadata to bypass a compatibility rejection.

## Read the contract's units

A policy consumer holding only `policy_meta.json` and `policy.npz` can
interpret the numbers without the training code: the top-level `units` object
describes the unit of every numeric contract field. Unit values are simple
machine-readable strings (`rad`, `rad/s`, `m`, `m/s`, `N*m`, `N*m/rad`,
`N*m*s/rad`, `s`, `dimensionless`); mixed vectors carry ordered
`{name, width, unit}` segments instead of a single claim. The meanings live
here, not in the payload.

- `units.obs`: one entry per `obs_layout` component — a unit string for
  uniform components (normalized signals like `gravity`, `last_act` or
  `foot_contact` are explicitly `dimensionless`), an element-ordered unit
  list for `command`, and segments for the mixed `proprio_history` (frames
  of joint_pos rad + joint_vel rad/s + last_act dimensionless, oldest frame
  first) and `env_factors` (per-actuator nominal ratios and the foot
  friction coefficients, dimensionless, ending with three `ipos_offset`
  body-CoM entries in metres).
- `units.command`: the command vector's single descriptor — ordered
  `components` (key, name, unit: forward m/s, lateral m/s, yaw rate rad/s,
  standing height m) plus the same ordered unit lists for `command_low`,
  `command_high` and `command_fill` (fill covers the dims past `vx/vy/wz`,
  i.e. the height).
- `units.joints`: `home_ctrl`, `anchor_ctrl`, `action_scale`, the target
  and ctrl bounds and `knee_singularity` in radians; `action_scale` is the
  radian offset per unit of (dimensionless) filtered action.
- `units.actions`: segments of the action vector — `position` (12,
  dimensionless, tanh-bounded; joint targets in rad are `anchor_ctrl +
  action_scale * filtered`), plus `torque` (12, dimensionless) only when
  the tau_ff head is on. `tau_ff.scale` maps it to N·m (clipped to
  +-scale, applied on top of the PD servo); `action_filter` is a
  dimensionless EMA coefficient.
- `units.height_table`: commanded `heights` in metres against `dsecond`/
  `dthird` joint offsets in radians; `leg_sign` (variant legs only) is a
  dimensionless per-leg direction, +-1.
- `units.pd`, `units.timing`: the trained-against servo — kp N·m/rad, kd
  N·m·s/rad, max_torque N·m — and the control period in seconds.

Backwards compatibility: the block is additive. `schema_version` stays 2, no
existing key, value or ordering changes, runtimes written before it simply
ignore it, and its absence marks a pre-units schema-2 export — not an error.
The reverse direction is strict: exporting a policy whose actor observes a
component with no unit defined in `wojtek_rl/deploy_contract.py` fails rather
than shipping a silent default, so a new observation must be classified and
given its unit before a policy using it can ship.

## Publish a keeper

Publish only after the candidate meets the chosen evaluation criteria. An
artifact repository should contain the deployment pair, source checkpoint,
`run.json`, a model card describing hardware/task support, evaluation results
and enough provenance to reproduce them. Keep the policy reference pinned to
an immutable revision for operation.

```bash
# Run from the repository root, after creating the intended artifact repository.
hf upload <organization>/<policy-name> \
  training/runs/wojtek_candidate/deploy . --include 'policy*'
```

Upload checkpoint and report files separately as required by that repository's
layout. The command above publishes only the deployment pair. Private keeper
access needs `HF_TOKEN` or `hf auth login`; a local exported directory works
without either.

The default robot pins live in
[`wojtek_policy/robots.py`](../../ros/src/wojtek_policy/wojtek_policy/robots.py).
Changing a pin is a reviewable configuration change. The stock training demo
default and ROS profile pin are separate settings; pass an explicit reference
when comparing them.

## Deploy and roll back

Before physical deployment, complete the revision-specific commissioning checks
and arrange the correct folded pose. Record the previous policy reference and
effective robot/service configuration. From the repository root:

```bash
./ros/deploy.sh --policy <organization>/<policy-name>@<revision>
```

This fetches and syncs the policy and writes the robot's override. The deployment
script restarts the robot service only when it is enabled; inspect the effective
service rather than assuming a restart occurred. The robot can then load its
cached pinned artifact without internet access.

To restore a previous override, deploy its exact reference. A plain
`./ros/deploy.sh` clears the override and returns to the current profile pin;
it does not necessarily restore the last policy you ran. Restore the previous
code/configuration and calibration separately if those also changed. Follow
the operator runbook for shutdown and startup; disarm does not remove torque.

`WOJTEK_POLICY` affects desk/simulation sessions only. `WOJTEK_ROBOT` is read
by deployment; provisioning writes the selected profile into the robot service.
Changing that variable alone does not change an already installed service.
