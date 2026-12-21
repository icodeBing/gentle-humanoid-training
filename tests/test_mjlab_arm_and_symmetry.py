"""Unit tests for G1 arm anti-jitter rewards, feet_yaw_alignment, and mirror symmetry."""

import math
import sys
import types
import unittest
from types import SimpleNamespace

import torch

from gentle_mjlab.symmetry import G1SettleMirrorHelper, build_body_swap, build_joint_mirror

G1_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
G1_FORCE_BODIES = [
    "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
]
G1_HEIGHT_BODIES = ["pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"]
G1_FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def _load_regularization():
    """Import regularization from gentle_mjlab.env_cfg with lightweight mjlab stubs if needed."""
    stub_names = [
        "mjlab", "mjlab.envs", "mjlab.envs.mdp", "mjlab.envs.mdp.dr",
        "mjlab.envs.mdp.actions", "mjlab.envs.mdp.actions.actions",
        "mjlab.managers", "mjlab.managers.event_manager", "mjlab.managers.metrics_manager",
        "mjlab.managers.observation_manager", "mjlab.managers.reward_manager",
        "mjlab.managers.scene_entity_config", "mjlab.managers.termination_manager",
        "mjlab.managers.command_manager",
        "mjlab.scene", "mjlab.sensor", "mjlab.sim", "mjlab.terrains", "mjlab.viewer",
        "mjlab.entity", "mjlab.asset_zoo", "mjlab.asset_zoo.robots",
        "mjlab.asset_zoo.robots.unitree_g1", "mjlab.asset_zoo.robots.unitree_g1.g1_constants",
    ]
    added = []
    for mod in stub_names:
        if mod not in sys.modules:
            m = types.ModuleType(mod)
            sys.modules[mod] = m
            added.append(mod)
    if added:
        class _Dummy:
            pass
        sys.modules["mjlab.envs"].ManagerBasedRlEnvCfg = _Dummy
        sys.modules["mjlab.envs"].mdp = sys.modules["mjlab.envs.mdp"]
        sys.modules["mjlab.envs.mdp"].dr = sys.modules["mjlab.envs.mdp.dr"]
        sys.modules["mjlab.envs.mdp.actions.actions"].JointPositionAction = _Dummy
        sys.modules["mjlab.envs.mdp.actions.actions"].JointPositionActionCfg = _Dummy
        sys.modules["mjlab.managers.command_manager"].CommandTerm = _Dummy
        sys.modules["mjlab.managers.command_manager"].CommandTermCfg = _Dummy
        sys.modules["mjlab.managers.event_manager"].EventTermCfg = _Dummy
        sys.modules["mjlab.managers.metrics_manager"].MetricsTermCfg = _Dummy
        sys.modules["mjlab.managers.observation_manager"].ObservationGroupCfg = _Dummy
        sys.modules["mjlab.managers.observation_manager"].ObservationTermCfg = _Dummy
        sys.modules["mjlab.managers.reward_manager"].RewardTermCfg = _Dummy
        sys.modules["mjlab.managers.scene_entity_config"].SceneEntityCfg = _Dummy
        sys.modules["mjlab.managers.termination_manager"].TerminationTermCfg = _Dummy
        sys.modules["mjlab.scene"].SceneCfg = _Dummy
        sys.modules["mjlab.sensor"].ContactMatch = _Dummy
        sys.modules["mjlab.sensor"].ContactSensorCfg = _Dummy
        sys.modules["mjlab.sim"].MujocoCfg = _Dummy
        sys.modules["mjlab.sim"].SimulationCfg = _Dummy
        sys.modules["mjlab.terrains"].TerrainEntityCfg = _Dummy
        sys.modules["mjlab.viewer"].ViewerConfig = _Dummy
        sys.modules["mjlab.entity"].EntityCfg = _Dummy
        g1c = sys.modules["mjlab.asset_zoo.robots.unitree_g1.g1_constants"]
        g1c.FULL_COLLISION = _Dummy()
        g1c.get_g1_robot_cfg = lambda: _Dummy()
        g1c.get_spec = lambda: _Dummy()
    from gentle_mjlab.env_cfg import regularization
    return regularization


def _quat_from_yaw(yaw_rad: float) -> list[float]:
    return [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]


def _make_mock_env(num_envs=2):
    import re
    body_names = ["pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"] + G1_FORCE_BODIES

    def find_joints(pattern):
        ids = [i for i, n in enumerate(G1_JOINTS) if re.match(pattern, n)]
        return ids, [G1_JOINTS[i] for i in ids]

    q_def = torch.zeros(num_envs, len(G1_JOINTS))
    q_def[:, G1_JOINTS.index("left_shoulder_roll_joint")] = 0.16
    q_def[:, G1_JOINTS.index("right_shoulder_roll_joint")] = -0.16

    foot_quats = torch.tensor([[_quat_from_yaw(0.0), _quat_from_yaw(0.0)] for _ in range(num_envs)], dtype=torch.float32)
    body_quats = torch.zeros(num_envs, len(body_names), 4)
    body_quats[..., 0] = 1.0
    body_quats[:, 2:4] = foot_quats

    robot_data = SimpleNamespace(
        joint_pos=q_def.clone(),
        default_joint_pos=q_def.clone(),
        joint_vel=torch.zeros(num_envs, len(G1_JOINTS)),
        body_link_quat_w=body_quats,
        root_link_quat_w=torch.tensor([[1., 0., 0., 0.]] * num_envs),
    )
    robot = SimpleNamespace(joint_names=G1_JOINTS, body_names=body_names, data=robot_data, find_joints=find_joints)
    task = SimpleNamespace(
        foot_asset_ids=[2, 3],
        force_apply_idx_asset=torch.tensor(list(range(4, 10)), dtype=torch.long),
        force_enable=torch.zeros(num_envs, 6, 1, dtype=torch.bool),
        force_keypoint_b=torch.zeros(num_envs, 6, 3),
        nominal_hand_b=torch.zeros(num_envs, 6, 3),
        heading_mode="follow_pull",
        target_yaw_rate=torch.zeros(num_envs),
        _reward_value=lambda name, cur: cur,
    )
    action_term = SimpleNamespace(last_substep_velocity=torch.zeros(num_envs, len(G1_JOINTS)))
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": robot, "feet_ground_contact": SimpleNamespace(data=SimpleNamespace())},
        command_manager=SimpleNamespace(get_term=lambda k: SimpleNamespace(task=task)),
        action_manager=SimpleNamespace(get_term=lambda k: action_term),
    )
    return env, robot_data, task, action_term


class MirrorSymmetryTests(unittest.TestCase):
    def test_involution_and_default_pose_invariance(self):
        helper = G1SettleMirrorHelper(G1_JOINTS, G1_FORCE_BODIES, G1_HEIGHT_BODIES, G1_FEET)
        torch.manual_seed(0)
        act = torch.randn(4, 29)
        pol = torch.randn(4, 326)
        priv = torch.randn(4, 487)

        self.assertTrue(torch.allclose(helper.mirror_actions(helper.mirror_actions(act)), act))
        self.assertTrue(torch.allclose(helper.mirror_policy(helper.mirror_policy(pol)), pol))
        self.assertTrue(torch.allclose(helper.mirror_priv(helper.mirror_priv(priv)), priv))

        # G1 nominal default pose must map to itself under left-right mirror.
        q_def = torch.zeros(1, 29)
        q_def[0, G1_JOINTS.index("left_hip_pitch_joint")] = -0.28
        q_def[0, G1_JOINTS.index("right_hip_pitch_joint")] = -0.28
        q_def[0, G1_JOINTS.index("left_shoulder_roll_joint")] = 0.16
        q_def[0, G1_JOINTS.index("right_shoulder_roll_joint")] = -0.16
        self.assertTrue(torch.allclose(helper.mirror_actions(q_def), q_def))

    def test_physical_force_and_heading_mirror(self):
        helper = G1SettleMirrorHelper(G1_JOINTS, G1_FORCE_BODIES, G1_HEIGHT_BODIES, G1_FEET)
        pol = torch.zeros(1, 326)
        pol[0, 0] = 15.0  # safe_force
        pol[0, 1:3] = torch.tensor([0.8, 0.6])  # cos, sin
        mp = helper.mirror_policy(pol)
        self.assertAlmostEqual(float(mp[0, 0]), 15.0)
        self.assertAlmostEqual(float(mp[0, 1]), 0.8)
        self.assertAlmostEqual(float(mp[0, 2]), -0.6)

        priv = torch.zeros(1, 487)
        # First force body is left_shoulder_yaw_link -> mirror moves it to index 1 (right_shoulder_yaw_link) with y flipped.
        priv[0, 0:3] = torch.tensor([1.0, 2.0, 3.0])
        mpriv = helper.mirror_priv(priv)
        self.assertTrue(torch.allclose(mpriv[0, 0:3], torch.zeros(3)))
        self.assertTrue(torch.allclose(mpriv[0, 3:6], torch.tensor([1.0, -2.0, 3.0])))

    def test_mirror_obs_dict_preserves_extra_keys(self):
        helper = G1SettleMirrorHelper(G1_JOINTS, G1_FORCE_BODIES, G1_HEIGHT_BODIES, G1_FEET)
        obs = {
            "policy": torch.randn(2, 326),
            "priv": torch.randn(2, 487),
            "oracle_velocity": torch.tensor([[1.0, 2.0, 3.0], [-1.0, -0.5, 0.2]]),
        }
        m = helper.mirror_obs(obs)
        self.assertTrue(torch.allclose(m["oracle_velocity"][0], torch.tensor([1.0, -2.0, 3.0])))


class ArmAndFeetRewardTests(unittest.TestCase):
    def test_idle_arm_posture_is_strictly_side_gated(self):
        reg = _load_regularization()
        env, rd, task, _ = _make_mock_env(2)
        # Both arms at default, unloaded -> positive reward (1.2).
        r0 = reg(env, "idle_arm_posture")
        self.assertTrue(torch.allclose(r0, torch.full((2,), 1.2), atol=1e-5))

        # Load left arm in env 0 and deflect left arm strongly -> left side must contribute 0!
        task.force_enable[0, 0, 0] = True
        rd.joint_pos[0, G1_JOINTS.index("left_shoulder_pitch_joint")] = 1.5
        r_loaded = reg(env, "idle_arm_posture")
        # Env 0: left loaded (0.0) + right idle at default (1.2) -> 0.5 * 1.2 = 0.6.
        self.assertAlmostEqual(float(r_loaded[0]), 0.6, places=5)
        # Env 1: both unloaded at default -> 1.2.
        self.assertAlmostEqual(float(r_loaded[1]), 1.2, places=5)

    def test_arm_nullspace_penalizes_wrist_and_yaw_not_comfort_cone(self):
        reg = _load_regularization()
        env, rd, _, _ = _make_mock_env(1)
        # Inside comfort cone for shoulder_pitch -> strictly 0 penalty.
        rd.joint_pos[0, G1_JOINTS.index("left_shoulder_pitch_joint")] = 0.40
        self.assertAlmostEqual(float(reg(env, "arm_nullspace")[0]), 0.0, places=6)

        # Wrist roll/pitch/yaw deflection is penalized directly.
        rd.joint_pos[0, G1_JOINTS.index("right_wrist_pitch_joint")] = 0.50
        self.assertLess(float(reg(env, "arm_nullspace")[0]), -0.04)

    def test_arm_joint_vel_l2_weights_wrists_heavier(self):
        reg = _load_regularization()
        env, rd, _, act = _make_mock_env(2)
        rd.joint_vel[0, G1_JOINTS.index("left_elbow_joint")] = 2.0
        act.last_substep_velocity[0, G1_JOINTS.index("left_elbow_joint")] = 2.0
        rd.joint_vel[1, G1_JOINTS.index("left_wrist_pitch_joint")] = 2.0
        act.last_substep_velocity[1, G1_JOINTS.index("left_wrist_pitch_joint")] = 2.0
        r = reg(env, "arm_joint_vel_l2", wrist_mult=2.0)
        self.assertAlmostEqual(float(r[0]), -4.0, places=5)
        self.assertAlmostEqual(float(r[1]), -8.0, places=5)

    def test_feet_yaw_alignment_penalizes_toe_in_more_and_gates_on_turn(self):
        reg = _load_regularization()
        env, rd, task, _ = _make_mock_env(3)
        angle = 0.3  # rad (~17 deg)
        # Env 0: right foot toe-in (+angle). Env 1: left foot toe-in (-angle). Env 2: right foot toe-out (-angle).
        rd.body_link_quat_w[0, 3] = torch.tensor(_quat_from_yaw(+angle))
        rd.body_link_quat_w[1, 2] = torch.tensor(_quat_from_yaw(-angle))
        rd.body_link_quat_w[2, 3] = torch.tensor(_quat_from_yaw(-angle))
        r = reg(env, "feet_yaw_alignment", toe_in_mult=2.0)
        # Left and right toe-in are perfectly symmetric and 3x stronger than toe-out!
        self.assertAlmostEqual(float(r[0]), float(r[1]), places=5)
        self.assertAlmostEqual(float(r[0]), 3.0 * float(r[2]), places=5)

        # Active yaw turn relaxes penalty to 0.35x.
        task.target_yaw_rate[:] = 0.6
        r_turn = reg(env, "feet_yaw_alignment", toe_in_mult=2.0)
        self.assertTrue(torch.allclose(r_turn, 0.35 * r, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
