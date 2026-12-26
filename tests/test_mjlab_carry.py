"""Unit and integration tests for the decoupled Plan-B collaborative box-carrying task."""

from types import SimpleNamespace
import unittest

import torch

from gentle_mjlab.env_cfg import make_env_cfg, regularization
from gentle_mjlab.gait_reward import LowerBodyVariablePosture
from gentle_mjlab.learning import SettleActor, runner_config
from gentle_mjlab.standing import StandingImpedanceCommand
from gentle_mjlab.symmetry import G1SettleMirrorHelper
from gentle_mjlab.task import CARRY_CONFIG, SOURCE_CONFIG, task_config_path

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

BODY_NAMES = [
    "pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
]


def _make_mock_command(num_envs=8, **kwargs):
    q_def = torch.zeros(num_envs, len(G1_JOINTS))
    q_def[:, G1_JOINTS.index("left_shoulder_pitch_joint")] = 0.35
    q_def[:, G1_JOINTS.index("right_shoulder_pitch_joint")] = 0.35
    q_def[:, G1_JOINTS.index("left_shoulder_roll_joint")] = 0.16
    q_def[:, G1_JOINTS.index("right_shoulder_roll_joint")] = -0.16
    q_def[:, G1_JOINTS.index("left_elbow_joint")] = 0.87
    q_def[:, G1_JOINTS.index("right_elbow_joint")] = 0.87

    root_pos = torch.zeros(num_envs, 3)
    root_pos[:, 2] = 0.78
    root_quat = torch.zeros(num_envs, 4)
    root_quat[:, 0] = 1.0
    body_pos = torch.zeros(num_envs, len(BODY_NAMES), 3)
    body_pos[:, 8] = torch.tensor([0.22, 0.18, 0.89])
    body_pos[:, 9] = torch.tensor([0.22, -0.18, 0.89])
    body_quat = torch.zeros(num_envs, len(BODY_NAMES), 4)
    body_quat[..., 0] = 1.0

    data = SimpleNamespace(
        default_root_state=torch.cat([root_pos, root_quat, torch.zeros(num_envs, 6)], dim=-1),
        default_joint_pos=q_def.clone(),
        default_joint_vel=torch.zeros_like(q_def),
        root_pos_w=root_pos,
        root_quat_w=root_quat,
        root_lin_vel_w=torch.zeros(num_envs, 3),
        root_link_lin_vel_w=torch.zeros(num_envs, 3),
        root_ang_vel_w=torch.zeros(num_envs, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).expand(num_envs, -1).clone(),
        body_pos_w=body_pos,
        body_quat_w=body_quat,
        body_lin_vel_w=torch.zeros(num_envs, len(BODY_NAMES), 3),
        body_link_lin_vel_w=torch.zeros(num_envs, len(BODY_NAMES), 3),
        joint_pos=q_def.clone(),
        joint_vel=torch.zeros_like(q_def),
    )

    def find_bodies(pattern):
        import re
        ids = [i for i, n in enumerate(BODY_NAMES) if re.match(pattern, n)]
        return ids, [BODY_NAMES[i] for i in ids]

    robot = SimpleNamespace(
        data=data,
        body_names=BODY_NAMES,
        joint_names=G1_JOINTS,
        num_bodies=len(BODY_NAMES),
        find_bodies=find_bodies,
    )
    contact = SimpleNamespace(
        data=SimpleNamespace(
            current_contact_time=torch.ones(num_envs, 2),
            last_air_time=torch.zeros(num_envs, 2),
        ),
        find_bodies=lambda p: ([0, 1], ["left_ankle_roll_link", "right_ankle_roll_link"]),
        compute_first_contact=lambda dt: torch.zeros(num_envs, 2, dtype=torch.bool),
    )
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        physics_dt=0.005,
        step_dt=0.02,
        scene={"robot": robot, "contact_forces": contact},
    )
    defaults = dict(
        threshold_following=True,
        following_rewards=True,
        link_velocity_tracking=True,
        focused_tracking=True,
        hand_reference_limit=0.25,
        force_body_sampling="balanced_hands",
        body_patterns=[".*shoulder_yaw_link", ".*wrist_roll_link", ".*wrist_yaw_link"],
        heading_mode="follow_pull",
    )
    defaults.update(kwargs)
    c = StandingImpedanceCommand(env, **defaults)
    c.root_height_ref[:] = 0.78
    c.base_root_height_ref[:] = 0.78
    return c


class CarryTaskUnitTests(unittest.TestCase):
    def test_task_configs_are_decoupled(self):
        self.assertEqual(task_config_path("settle"), SOURCE_CONFIG)
        self.assertEqual(task_config_path("carry"), CARRY_CONFIG)
        self.assertTrue(CARRY_CONFIG.is_file())
        with self.assertRaises(ValueError):
            task_config_path("unknown")

        base_c = _make_mock_command(num_envs=2)
        self.assertFalse(base_c.carry_pose_enabled)
        self.assertFalse(base_c.anisotropic_admittance)
        self.assertFalse(base_c.dual_spring_height)
        self.assertFalse(base_c.carry_load_enabled)

    def test_plan_b_pose_sampling_preserves_default_and_exact_mirror_symmetry(self):
        torch.manual_seed(0)
        c = _make_mock_command(num_envs=64, carry_pose_enabled=True, carry_default_pose_prob=0.25)
        c.sample_target_pose(torch.arange(64))
        frac = c.carry_pose_active.float().mean().item()
        self.assertGreater(frac, 0.50)
        self.assertLess(frac, 0.95)
        # Default-pose envs must exactly match init_joint_pos.
        default_ids = (~c.carry_pose_active).nonzero(as_tuple=False).squeeze(-1)
        torch.testing.assert_close(c.target_joint_pos[default_ids], c.init_joint_pos.expand(64, -1)[default_ids])

        # Every sampled pose must be strictly X-Z mirror symmetric.
        helper = G1SettleMirrorHelper(
            G1_JOINTS,
            BODY_NAMES[4:],
            BODY_NAMES[:4],
            ["left_ankle_roll_link", "right_ankle_roll_link"],
        )
        torch.testing.assert_close(helper._mirror_joints(c.target_joint_pos), c.target_joint_pos)

        # Named presets should deterministically set expected arm poses.
        c.set_eval_carry_pose("clamp")
        c.sample_target_pose(torch.tensor([0, 1]))
        self.assertTrue(c.carry_pose_active[:2].all().item())
        self.assertAlmostEqual(c.target_joint_pos[0, G1_JOINTS.index("left_shoulder_yaw_joint")].item(), -0.20, places=5)
        self.assertAlmostEqual(c.target_joint_pos[0, G1_JOINTS.index("right_shoulder_yaw_joint")].item(), 0.20, places=5)

    def test_spring_b_axis_decoupling_keeps_low_xy_compliance_and_high_z_anti_sag(self):
        # Compare baseline isotropic vs carry anisotropic under 30 N downward load with low F_safe=10 N.
        base = _make_mock_command(num_envs=1, anisotropic_admittance=False)
        aniso = _make_mock_command(num_envs=1, anisotropic_admittance=True, arm_z_stiffness=600.0, arm_z_force_limit=45.0)
        for c in (base, aniso):
            c.eval_safe_force = 10.0
            c.safe_force_limit[:] = 10.0
            c.set_eval_force_schedule("stable", start_s=0.0)
            c.set_eval_stable_force(30.0, [0.0, 0.0, -1.0])
            c.eval_force_body_mask[:] = False
            c.eval_force_body_mask[4] = True
            for _ in range(40):
                c.before_update()
        base_sag = (base.nominal_hand_b[0, 4, 2] - base.force_keypoint_b[0, 4, 2]).item()
        aniso_sag = (aniso.nominal_hand_b[0, 4, 2] - aniso.force_keypoint_b[0, 4, 2]).item()
        # Isotropic caps z drive at 10 N < 30 N, so hand collapses all the way to the 0.25 m bound.
        self.assertGreater(base_sag, 0.20)
        # Anisotropic holds 30 N at ~30/600 = 0.05 m (anti-sag).
        self.assertAlmostEqual(aniso_sag, 0.05, delta=0.01)

        # Horizontal xy under 25 N (> F_safe=10 N) must still yield compliantly in anisotropic mode.
        aniso_xy = _make_mock_command(num_envs=1, anisotropic_admittance=True, arm_z_stiffness=600.0, arm_z_force_limit=45.0)
        aniso_xy.eval_safe_force = 10.0
        aniso_xy.safe_force_limit[:] = 10.0
        aniso_xy.set_eval_force_schedule("stable", start_s=0.0)
        aniso_xy.set_eval_stable_force(25.0, [1.0, 0.0, 0.0])
        aniso_xy.eval_force_body_mask[:] = False
        aniso_xy.eval_force_body_mask[4] = True
        for _ in range(40):
            aniso_xy.before_update()
        xy_disp = (aniso_xy.force_keypoint_b[0, 4, 0] - aniso_xy.nominal_hand_b[0, 4, 0]).item()
        self.assertGreater(xy_disp, 0.20)
        self.assertLessEqual(aniso_xy.force_drive_b[0, 4, :2].norm().item(), 10.0 + 1e-4)

    def test_dual_spring_height_sharing_and_clamping(self):
        c = _make_mock_command(
            num_envs=1,
            anisotropic_admittance=True,
            arm_z_stiffness=600.0,
            dual_spring_height=True,
            leg_stiffness=1200.0,
            pelvis_max_drop=0.08,
            pelvis_height_alpha=1.0,
        )
        self.assertAlmostEqual(c.dual_spring_alpha_z, 600.0 / 1800.0, places=6)
        loads = torch.zeros(1, 6, 3)
        loads[0, 4, 2] = -18.0
        loads[0, 5, 2] = -18.0  # 36 N total downward -> 36 / 1200 = 0.03 m drop
        c._update_body_reference(loads)
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78 - 0.03, places=5)
        # Pure vertical payload must NOT trigger horizontal walking.
        torch.testing.assert_close(c.root_vel_ref_w, torch.zeros(1, 3))

        # Extreme downward load must be strictly clamped at pelvis_max_drop (0.08 m).
        loads[0, 4, 2] = -100.0
        loads[0, 5, 2] = -100.0
        c._update_body_reference(loads)
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78 - 0.08, places=5)

        # Unloading restores base standing height.
        c._update_body_reference(torch.zeros_like(loads))
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78, places=5)

    def test_threshold_pelvis_squat_deadzone_and_relief_recovery(self):
        c = _make_mock_command(
            num_envs=1,
            anisotropic_admittance=True,
            arm_z_stiffness=800.0,
            dual_spring_height=True,
            pelvis_drop_threshold=12.0,
            leg_stiffness=500.0,
            pelvis_max_drop=0.08,
            pelvis_height_alpha=1.0,
            stand_height_sigma=0.03,
        )
        loads = torch.zeros(1, 6, 3)
        # Below threshold (10 N <= 12 N): strictly 0 pelvis drop (upright).
        loads[0, 4, 2] = -5.0
        loads[0, 5, 2] = -5.0
        c._update_body_reference(loads)
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78, places=5)

        # Above threshold (32 N -> 20 N excess / 500 = 0.04 m drop).
        loads[0, 4, 2] = -16.0
        loads[0, 5, 2] = -16.0
        c._update_body_reference(loads)
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78 - 0.04, places=5)

        # Partner lifts half the load (down to 16 N -> 4 N excess / 500 = 0.008 m drop -> pelvis rises).
        loads[0, 4, 2] = -8.0
        loads[0, 5, 2] = -8.0
        c._update_body_reference(loads)
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78 - 0.008, places=5)

        # Full relief below threshold (8 N <= 12 N) -> returns to full standing height.
        loads[0, 4, 2] = -4.0
        loads[0, 5, 2] = -4.0
        c._update_body_reference(loads)
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78, places=5)

    def test_async_vertical_channel_decouples_from_horizontal_and_caps_independently(self):
        torch.manual_seed(0)
        c = _make_mock_command(
            num_envs=16,
            carry_pose_enabled=True,
            carry_default_pose_prob=0.0,
            carry_load_enabled=True,
            carry_async_vertical=True,
            carry_vertical_load_prob=1.0,
            carry_vertical_load_range=(15.0, 45.0),
            carry_vertical_hold_range=(10, 15),
            carry_vertical_ramp_range=(5, 10),
            carry_vertical_fast_ramp_range=(2, 4),
            carry_vertical_fast_ramp_prob=0.5,
            anisotropic_admittance=True,
            net_force_limit=60.0,
            net_vertical_force_limit=65.0,
            pelvis_drop_threshold=12.0,
        )
        c.carry_pose_active[:] = True
        c.load_curriculum_scale = 1.0
        c.force_reset(torch.arange(16))
        # Freeze horizontal force_scale at 0 while advancing async vertical timeline:
        # vertical loads must still ramp up independently of horizontal events.
        c.force_scale.zero_()
        c._horiz_force_enable.zero_()
        for _ in range(12):
            c._update_async_vertical()
        vert_mag = (-c.vert_current_force_w.sum(dim=1)[:, 2])
        self.assertTrue((vert_mag > 10.0).all().item())
        self.assertTrue(c.force_enable[:, c.left_hand_force_idx, 0].all().item())
        self.assertTrue(c.force_enable[:, c.right_hand_force_idx, 0].all().item())

        # Independent XY/Z capping: adding 50 N vertical load must NOT attenuate a 30 N horizontal pull.
        c.load_is_constant[:] = True
        c.force_scale[:] = 1.0
        c.constant_force_w.zero_()
        c.constant_force_w[:, c.left_hand_force_idx, 0] = 15.0
        c.constant_force_w[:, c.right_hand_force_idx, 0] = 15.0
        c.force_enable[:, c.left_hand_force_idx, 0] = True
        c.force_enable[:, c.right_hand_force_idx, 0] = True
        c.carry_opposing_force_b.zero_()
        c.vert_current_force_w.zero_()
        c.vert_current_force_w[:, c.left_hand_force_idx, 2] = -25.0
        c.vert_current_force_w[:, c.right_hand_force_idx, 2] = -25.0
        load_w = c._physical_load_w(c._current_hand_b())
        net = load_w.sum(dim=1)
        torch.testing.assert_close(net[:, 0], torch.full((16,), 30.0), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(net[:, 2], torch.full((16,), -50.0), atol=1e-4, rtol=1e-4)

        # When vertical load returns to 0, force_enable reverts to _horiz_force_enable cleanly.
        c._horiz_force_enable.zero_()
        c.vert_start_force_w.zero_()
        c.vert_target_force_w.zero_()
        c.vert_age.zero_()
        c.vert_ramp_steps.fill_(1)
        c.vert_hold_steps.fill_(100)
        c._update_async_vertical()
        self.assertFalse(c.force_enable.any().item())

    def test_lower_body_posture_relaxes_only_sagittal_joints_during_squat(self):
        c = _make_mock_command(
            num_envs=2,
            dual_spring_height=True,
            pelvis_drop_threshold=12.0,
            leg_stiffness=500.0,
            stand_height_sigma=0.03,
        )
        # Env 0: upright target (0 drop); Env 1: squatting target (5 cm drop).
        c.root_height_ref[0, 0] = 0.78
        c.root_height_ref[1, 0] = 0.73
        robot = c.env.scene["robot"]
        # Give both envs a symmetric squat bend on knees (+0.4 rad), hips (-0.2 rad), ankles (-0.2 rad).
        q_squat = robot.data.default_joint_pos.clone()
        for side in ("left_", "right_"):
            q_squat[:, G1_JOINTS.index(f"{side}knee_joint")] += 0.40
            q_squat[:, G1_JOINTS.index(f"{side}hip_pitch_joint")] -= 0.20
            q_squat[:, G1_JOINTS.index(f"{side}ankle_pitch_joint")] -= 0.20
        robot.data.joint_pos = q_squat
        env = SimpleNamespace(
            device="cpu",
            scene={"robot": robot},
            command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(task=c)),
        )
        posture = LowerBodyVariablePosture(None, env)
        r = posture(env, walking_threshold=0.05, squat_relax_std=0.80, squat_relax_drop_m=0.02)
        # Env 0 (no squat target) is heavily penalized for squatting; Env 1 (squat target) stays > 0.85.
        self.assertLess(r[0].item(), 0.01)
        self.assertGreater(r[1].item(), 0.85)
        # Non-sagittal roll deviation must still be strictly penalized even while squatting.
        q_bad_roll = robot.data.default_joint_pos.clone()
        q_bad_roll[:, G1_JOINTS.index("left_hip_roll_joint")] += 0.25
        robot.data.joint_pos = q_bad_roll
        r_roll = posture(env, walking_threshold=0.05, squat_relax_std=0.80, squat_relax_drop_m=0.02)
        self.assertLess(r_roll[1].item(), 0.25)

        # Verify solo_under preset is registered and exact.
        c.carry_pose_enabled = True
        c.set_eval_carry_pose("solo_under")
        c.sample_target_pose(torch.tensor([0]))
        self.assertAlmostEqual(c.target_joint_pos[0, G1_JOINTS.index("left_shoulder_pitch_joint")].item(), -0.77, places=5)
        self.assertAlmostEqual(c.target_joint_pos[0, G1_JOINTS.index("right_wrist_roll_joint")].item(), -0.95, places=5)

    def test_additive_opposing_clamp_forces_cancel_net_planar_load(self):
        c = _make_mock_command(
            num_envs=1,
            carry_pose_enabled=True,
            carry_load_enabled=True,
            anisotropic_admittance=True,
        )
        c.force_enable[:] = False
        c.force_kp[:] = 0.0
        c.constant_force_w[:] = 0.0
        c.load_is_constant[:] = True
        c.force_scale[:] = 1.0
        c.carry_opposing_force_b[0, c.left_hand_force_idx, 1] = 12.0
        c.carry_opposing_force_b[0, c.right_hand_force_idx, 1] = -12.0
        c.force_enable[0, c.left_hand_force_idx, 0] = True
        c.force_enable[0, c.right_hand_force_idx, 0] = True

        load_w = c._physical_load_w(c._current_hand_b())
        # Net planar force must be zero even under 12 N bilateral opposing clamp.
        torch.testing.assert_close(load_w.sum(dim=1), torch.zeros(1, 3), atol=1e-5, rtol=1e-5)
        c._update_body_reference(load_w)
        torch.testing.assert_close(c.root_vel_ref_w, torch.zeros(1, 3))

        # Pure vertical carry load (20 N > F_safe=10 N) should not trigger horizontal force_exd_penalty.
        c.safe_force_limit[:] = 10.0
        c.load_is_constant[:] = False
        c.force_applied_w.zero_()
        c.force_applied_w[0, 4, 2] = -20.0
        pen, _ = c.force_exd_penalty()
        self.assertAlmostEqual(pen[0, 0].item(), 0.0, places=6)

    def test_eval_carry_overlay_combines_box_weight_clamp_and_stable_pull(self):
        c = _make_mock_command(
            num_envs=1,
            anisotropic_admittance=True,
            dual_spring_height=True,
            leg_stiffness=1200.0,
            pelvis_height_alpha=1.0,
        )
        c.eval_safe_force = 10.0
        c.safe_force_limit[:] = 10.0
        c.set_eval_force_schedule("stable", start_s=0.0)
        c.set_eval_stable_force(0.0, [1.0, 0.0, 0.0])
        c.eval_force_body_mask[:] = False
        c.eval_force_body_mask[c.left_hand_force_idx] = True
        c.eval_force_body_mask[c.right_hand_force_idx] = True

        # Pure box weight 24 N + bilateral clamp ±12 N/hand -> zero planar net force, pelvis drops 2 cm.
        c.set_eval_carry_loads(vertical_n=24.0, opposing_n=12.0)
        c.before_update()
        c.step(0)
        torch.testing.assert_close(
            c.force_applied_w[0, c.left_hand_force_idx],
            torch.tensor([0.0, 12.0, -12.0]),
            atol=1e-5, rtol=1e-5,
        )
        torch.testing.assert_close(
            c.force_applied_w[0, c.right_hand_force_idx],
            torch.tensor([0.0, -12.0, -12.0]),
            atol=1e-5, rtol=1e-5,
        )
        torch.testing.assert_close(c.root_vel_ref_w, torch.zeros(1, 3))
        self.assertAlmostEqual(c.root_height_ref[0, 0].item(), 0.78 - 0.02, places=5)

        # Adding +10 N/hand (+20 N total) +X pull keeps box weight & clamp while triggering +X following.
        c.set_eval_stable_force(10.0, [1.0, 0.0, 0.0])
        c.before_update()
        c.step(0)
        torch.testing.assert_close(
            c.force_applied_w[0, c.left_hand_force_idx],
            torch.tensor([10.0, 12.0, -12.0]),
            atol=1e-5, rtol=1e-5,
        )
        torch.testing.assert_close(
            c.force_applied_w[0, c.right_hand_force_idx],
            torch.tensor([10.0, -12.0, -12.0]),
            atol=1e-5, rtol=1e-5,
        )
        self.assertGreater(c.root_vel_ref_w[0, 0].item(), 0.0)

    def test_arm_posture_rewards_track_target_carry_pose_and_arm_torque_penalizes_saturation(self):
        import re
        c = _make_mock_command(num_envs=2, carry_pose_enabled=True)
        c.set_eval_carry_pose("clamp")
        c.sample_target_pose(torch.tensor([0, 1]))
        q_carry = c.target_joint_pos.clone()
        q_default = c.init_joint_pos.expand(2, -1).clone()

        def find_joints(pattern):
            ids = [i for i, n in enumerate(G1_JOINTS) if re.match(pattern, n)]
            return ids, [G1_JOINTS[i] for i in ids]

        qfrc = torch.zeros(2, len(G1_JOINTS))
        # Env 1 saturates wrist (5 N·m) and shoulder (25 N·m); Env 0 stays light.
        qfrc[1, G1_JOINTS.index("left_wrist_pitch_joint")] = 5.0
        qfrc[1, G1_JOINTS.index("left_shoulder_pitch_joint")] = 25.0
        qfrc[0, G1_JOINTS.index("left_wrist_pitch_joint")] = 1.0
        qfrc[0, G1_JOINTS.index("left_shoulder_pitch_joint")] = 5.0

        robot_data = SimpleNamespace(
            joint_pos=torch.stack([q_carry[0], q_default[1]], dim=0),
            default_joint_pos=q_default,
            qfrc_actuator=qfrc,
        )
        robot = SimpleNamespace(body_names=BODY_NAMES, joint_names=G1_JOINTS, data=robot_data, find_joints=find_joints)
        c.force_enable.zero_()
        c.force_keypoint_b.zero_()
        c.nominal_hand_b.zero_()
        env = SimpleNamespace(
            num_envs=2, device="cpu",
            scene={"robot": robot, "feet_ground_contact": None},
            command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(task=c)),
        )
        idle_score = regularization(env, "idle_arm_posture")
        null_score = regularization(env, "arm_nullspace")
        torque_score = regularization(env, "arm_torque", wrist_limit_nm=5.0, shoulder_limit_nm=25.0, soft_ratio=0.70)
        # Env 0 matches the carry target pose -> higher idle score & zero nullspace penalty.
        self.assertGreater(idle_score[0].item(), idle_score[1].item())
        self.assertAlmostEqual(null_score[0].item(), 0.0, places=5)
        self.assertLess(null_score[1].item(), -0.05)
        # Env 1 has saturated wrist/shoulder torques -> much stronger penalty than Env 0.
        self.assertLess(torque_score[1].item(), torque_score[0].item() - 0.05)

    def test_real_mjlab_carry_and_settle_envs_step_cleanly(self):
        from mjlab.envs import ManagerBasedRlEnv

        for task_name in ("settle", "carry"):
            cfg = make_env_cfg(num_envs=2, seed=0, student_train=False, randomize=False, task_name=task_name)
            env = ManagerBasedRlEnv(cfg, device="cpu")
            try:
                term = env.command_manager.get_term("settle")
                if task_name == "carry":
                    term.task.set_eval_carry_pose("nominal")
                obs, _ = env.reset()
                self.assertEqual(obs["policy"].shape, (2, 326))
                self.assertEqual(obs["priv"].shape, (2, 487))
                if task_name == "carry":
                    # Physical arm pose at reset must match sampled target_joint_pos_obs.
                    torch.testing.assert_close(
                        env.scene["robot"].data.joint_pos,
                        term.task.target_joint_pos_obs(),
                        atol=1e-4, rtol=1e-4,
                    )
                    # nominal_hand_b must match the actual carry hand FK position (x > 0.15 m in front of pelvis).
                    self.assertGreater(term.task.nominal_hand_b[0, term.task.left_hand_force_idx, 0].item(), 0.15)
                helper = G1SettleMirrorHelper.from_env(env, device="cpu")
                mirrored = helper.mirror_obs(obs)
                self.assertEqual(mirrored["policy"].shape, obs["policy"].shape)

                model_cfg = runner_config("train")["actor"]
                for k in ("class_name", "cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                    model_cfg.pop(k, None)
                actor = SettleActor(obs, {"actor": ("policy", "priv")}, "actor", 29, **model_cfg)
                for _ in range(5):
                    with torch.no_grad():
                        act = actor(obs, stochastic_output=False)
                    obs, rew, term_b, trunc_b, _ = env.step(act)
                    self.assertTrue(torch.isfinite(obs["policy"]).all())
                    self.assertTrue(torch.isfinite(obs["priv"]).all())
                    self.assertTrue(torch.isfinite(rew).all())
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
