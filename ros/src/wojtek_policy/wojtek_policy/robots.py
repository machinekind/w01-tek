"""Robot profiles: the facts that change when the legs change.

There are several sets of legs for the Wojtek body. The stack has to agree with
itself about which one it is driving. The URDF has to show those legs. The
joint map has to match their joint convention. The default policy has to be
one trained on them. The knee clamp only makes sense on legs that have a
knee singularity. A profile keeps these four facts together, one profile per
robot, so a launch picks a robot once with robot:= and the rest follows.

This is the ROS twin of training/wojtek_rl/robots.py. A profile names the
training variant it runs, and a policy's policy_meta.json names the variant
it was trained on. The two must match before a policy reaches the drives.

Standard library only. deploy.sh imports this package on the operator PC,
where there is no ROS and no yaml.
"""

import sys
from dataclasses import dataclass

DEFAULT_ROBOT = "wojtek"


@dataclass(frozen=True)
class RobotProfile:
    name: str
    # The `legs` argument of the wojtek_body xacro macro in
    # wojtek_description/urdf/body.urdf.xacro.
    legs: str
    # The variant name in training/wojtek_rl/robots.py. A policy's
    # policy_meta.json carries it as "robot".
    training_robot: str
    # File name under wojtek_policy/config/ that maps MuJoCo joint angles to
    # URDF ones. It is a file for every robot, the identity map included.
    # Three readers take the map as a yaml path: policy_node, real_io_node
    # and the C++ MuJoCo hardware plugin. A file keeps all three unchanged.
    joint_map: str
    # The pinned default policy, "name@commit" without the organization, or
    # None when the robot has no deployable policy yet. The organization
    # comes from HF_ORGANIZATION at run time (see policy_source.py).
    default_policy: str | None
    # Whether policy_node clamps knee targets at the policy's knee
    # singularity angle.
    clamp_knee: bool
    # The scene a simulated plant loads when model_xml:= is not given, as a
    # package name and a path inside that package's share directory.
    sim_scene: tuple
    # Other training variants whose policies these legs run too: variants
    # with the same four-bar (the same link lengths and joint convention),
    # whose joint targets are therefore angles of this linkage as well.
    # Only the parts (masses, inertias, outline) differ.
    also_runs: tuple = ()


# The robot as built.
#   default_policy: a bringup runs it when no policy:= is given and no
#     override file is present. The pin is a commit on purpose. An unpinned
#     repo id follows main, so tomorrow's launch could silently run a
#     different policy. Only a pinned commit resolves from the store with no
#     network. The pin lives in this module rather than in the launch files
#     because deploy.sh has to resolve it too.
#   clamp_knee: the four-bar snaps through its singular branch past the
#     knee angle in the policy's contract. Crossing it under load can break
#     the linkage, so the clamp is on for this robot in every bringup.
#   sim_scene: the training scene plus the props the simulated camera has
#     something to see in (wojtek_pc/config/scene_sim.xml).
WOJTEK = RobotProfile(
    name="wojtek",
    legs="stock",
    training_robot="wojtek",
    joint_map="joint_map.yaml",
    default_policy=("wojtek-quiet-locomotion"
                    "@553795b13001cc1f519a4abc0235f275095129f8"),
    clamp_knee=True,
    sim_scene=("wojtek_pc", "config/scene_sim.xml"),
)

# The v6.27 four-bar legs on the same body (the v6.37a legs on the robot
# have the same kinematics). Training calls them legs_v627.
#   joint_map: no gear-correction offsets (the URDF and the training model
#     share the zero pose), but the hip of two legs and the knee of the other
#     two run the opposite way: the URDF keeps the drives' sense of rotation
#     (the drives did not change with the legs), the model has the
#     mechanism's own, mirrored between front and rear. The identity map
#     that stood here turned four drives the wrong way on the robot
#     (2026-10-23).
#   default_policy: wojtek_legs_v627_quiet_v1 (2026-10-23), encoder-only
#     observations like the stock pin, trained for a low body oscillation,
#     low mechanical work and soft touchdowns (training/docs/robots.md and
#     the model card). Chosen by the owner over the harder-stepping
#     loco_v3 and the slip-priced quiet_v2.
#   clamp_knee: off. These legs have no knee singularity angle. The export's
#     joint ranges stop the linkage short of its dead points on both sides,
#     so their policies carry knee_singularity null and the runtime refuses
#     the clamp for them.
#   sim_scene: the generated training scene for these legs. It has no props.
WOJTEK_V2 = RobotProfile(
    name="wojtek_v2",
    legs="legs_v627",
    training_robot="legs_v627",
    joint_map="joint_map_v627.yaml",
    default_policy=("wojtek_v2-quiet-locomotion"
                    "@a04c9511ec9ac2750790835a2b185ca368b5a953"),
    clamp_knee=False,
    sim_scene=("wojtek_description", "mujoco/legs_v627/scene_mjx.xml"),
)

# The robot as it is assembled from the parts that arrived: the v6.53 legs
# (the mechanical team's production release of 2026-11-18) with the RMD-X8
# motor cluster W5 and the K4 ball foot, on the same body. The four-bar is
# v6.27's (identical link lengths in the CAD), so the joint map, the
# convention and the policies of legs_v627 carry over; a test checks the
# joints of the two URDFs. The parts differ: masses (20.8 kg against
# 16.35), inertias, the outline, the hip joint 4 mm further out (the W5
# cluster), the 45 mm ball foot, and the lever's folding stop (17.0 deg
# contact, 18.0 deg controller limit, against 14.0 on v6.27), which moves
# the folded pose the robot zeroes in.
#   default_policy: wojtek_v2's (trained on legs_v627) until a policy is
#     trained on these parts.
#   sim_scene: the contact model (exact outline from the CAD, standoffs),
#     so a simulated robot lies and stands up from lying as this one does.
WOJTEK_V3 = RobotProfile(
    name="wojtek_v3",
    legs="legs_v653",
    training_robot="legs_v653",
    joint_map="joint_map_v627.yaml",
    default_policy=WOJTEK_V2.default_policy,
    clamp_knee=False,
    sim_scene=("wojtek_description", "mujoco/legs_v653/scene_contact.xml"),
    also_runs=("legs_v627",),
)

PROFILES = {p.name: p for p in (WOJTEK, WOJTEK_V2, WOJTEK_V3)}
NAMES = tuple(PROFILES)


def get(name: str) -> RobotProfile:
    if name not in PROFILES:
        raise ValueError(f"robot must be one of {NAMES}, got {name!r}")
    return PROFILES[name]


def policy_robot(meta: dict) -> str:
    """The training variant a policy_meta.json was exported for.

    Policies exported before the "robot" field existed were all trained on
    the stock legs. Training reads a run without the field the same way.
    """
    return meta.get("robot") or "wojtek"


def check_policy(meta: dict, robot: str, where: str = "the policy") -> None:
    """Refuse a policy that was trained for other legs than this robot's.

    A policy for the wrong legs must never reach the drives. Its joint
    targets would be angles of another linkage.
    """
    profile = get(robot)
    trained_on = policy_robot(meta)
    if trained_on not in (profile.training_robot, *profile.also_runs):
        raise ValueError(
            f"{where} was trained for robot {trained_on!r}, but this is "
            f"robot:={profile.name}, which runs {profile.training_robot!r} "
            f"policies. Pick a policy for these legs, or the robot:= that "
            f"matches the policy."
        )


def main(argv=None) -> int:
    """Print a profile's pinned policy, or an empty line when it has none.

    deploy.sh uses this to decide whether there is a default to resolve:
        python3 -m wojtek_policy.robots <robot>
    """
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print(f"usage: python3 -m wojtek_policy.robots <{'|'.join(NAMES)}>",
              file=sys.stderr)
        return 2
    try:
        profile = get(args[0])
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(profile.default_policy or "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
