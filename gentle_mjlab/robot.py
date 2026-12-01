"""G1 MJCF with the source SETTLE posture and actuator gains."""

from copy import deepcopy

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    FULL_COLLISION_WITHOUT_SELF, get_g1_robot_cfg, get_spec,
)
from mjlab.entity import EntityCfg


def settle_spec():
    spec = get_spec()
    # The stock mjlab XML has a wrist-yaw body with the rubber-hand geometry;
    # the task maps this body to the source hand interaction point.
    return spec


def robot_cfg():
    cfg = deepcopy(get_g1_robot_cfg())
    cfg.spec_fn = settle_spec
    cfg.collisions = (deepcopy(FULL_COLLISION_WITHOUT_SELF),)
    cfg.init_state = EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            ".*_hip_pitch_joint": -0.28, ".*_knee_joint": 0.5,
            ".*_ankle_pitch_joint": -0.23, ".*_elbow_joint": 0.87,
            "left_shoulder_roll_joint": 0.16, "right_shoulder_roll_joint": -0.16,
            ".*_shoulder_pitch_joint": 0.35,
        }, joint_vel={".*": 0.0},
    )
    # mjlab's stock G1 uses higher gains; preserve the Isaac task's gains.
    values = [
        (14.25062309787429, 0.907222843292423, 0.003609725),
        (40.17923847137318, 2.5578897650279457, 0.010177520),
        (99.09842777666113, 6.3088018534966395, 0.025101925),
        (16.77832748089279, 1.06814150219, 0.00425),
        (28.50124619574858, 1.814445686584846, 0.00721945),
        (28.50124619574858, 1.814445686584846, 0.00721945),
    ]
    for actuator, (kp, kd, armature) in zip(cfg.articulation.actuators, values, strict=True):
        actuator.stiffness, actuator.damping, actuator.armature = kp, kd, armature
    return cfg
