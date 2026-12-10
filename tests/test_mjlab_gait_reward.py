"""Verify official mjlab G1 lower-body gait and posture rewards on SETTLE."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from gentle_mjlab.compat import quat_apply_inverse
from gentle_mjlab.gait_reward import (
    G1_STD_STANDING,
    G1_STD_WALKING,
    gait_terms,
    resolve_joint_stds,
    sole_kinematics,
    variable_posture_reward,
)
from gentle_mjlab.replay import replay_gait_enabled


class GaitRewardTests(unittest.TestCase):
    def test_official_g1_clearance_swing_height_and_slip(self):
        # 0: swinging left foot at exact target 0.08m (zero clearance cost);
        # 1: shuffling left foot at 0.0m with 0.4 m/s speed (penalized by |0-0.08|*0.4);
        # 2: landing after 0.08m peak vs 0.20m peak (0.08m -> 0 cost, 0.20m -> -(1.5)^2);
        # 3: stationary command -> all costs zero.
        x = torch.tensor([.22, 0.])
        target = torch.stack([x, x, x, torch.zeros(2)])
        foot_vel = torch.zeros(4, 2, 3)
        foot_vel[0, 0, 0] = .4
        foot_vel[1, 0, 0] = .4
        foot_vel[3, 0, 0] = .4
        clearance = torch.tensor([[.08, 0.], [0., 0.], [0., 0.], [0., 0.]])
        sole_speed = torch.tensor([[.4, 0.], [.4, 0.], [0., 0.], [.4, 0.]])
        contact = torch.tensor([[False, True], [True, True], [True, True], [True, True]])
        peaks = torch.tensor([[0., 0.], [0., 0.], [.08, .20], [.20, 0.]])
        first = torch.tensor([[False, False], [False, False], [True, True], [True, False]])

        last_air = torch.tensor([[0., 0.], [0., 0.], [.05, .25], [.05, 0.]])
        clr_r, sw_r, slp_r, air_r, _, next_peaks, active = gait_terms(
            target, foot_vel, clearance, sole_speed, contact, peaks, first,
            command_threshold=.05, target_height=.08, last_air_time=last_air,
            air_time_min=.15, root_velocity=target,
        )
        torch.testing.assert_close(clr_r, torch.tensor([0., -.032, 0., 0.]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sw_r, torch.tensor([0., 0., -2.25, 0.]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(slp_r, torch.tensor([0., -.16, 0., 0.]), atol=1e-5, rtol=1e-5)
        # Env 2: left 0.05s (-0.10) + right 0.25s (+0.10) = 0.0; stationary env 3 = 0.0.
        torch.testing.assert_close(air_r, torch.tensor([0., 0., 0., 0.]), atol=1e-5, rtol=1e-5)
        # Peak tracked in air for env 0 left foot; reset on landing for env 2.
        torch.testing.assert_close(next_peaks[0], torch.tensor([.08, 0.]))
        torch.testing.assert_close(next_peaks[2], torch.tensor([0., 0.]))
        torch.testing.assert_close(active, torch.tensor([1., 1., 1., 0.]))

    def test_lower_body_variable_posture_excludes_arms_and_switches_by_speed(self):
        joints = (
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint",
            "left_ankle_pitch_joint", "waist_roll_joint", "left_shoulder_pitch_joint",
        )
        ids, walk_stds = resolve_joint_stds(joints, G1_STD_WALKING)
        _, stand_stds = resolve_joint_stds(joints, G1_STD_STANDING)
        self.assertEqual(ids, [0, 1, 2, 3, 4])  # shoulder excluded
        self.assertEqual(walk_stds, [0.30, 0.15, 0.35, 0.25, 0.08])
        self.assertEqual(stand_stds, [0.05] * 5)

        q = torch.full((2, 5), 0.10)
        q_def = torch.zeros_like(q)
        speed = torch.tensor([0.0, 0.20])
        r = variable_posture_reward(
            q, q_def, speed,
            torch.tensor([stand_stds]), torch.tensor([walk_stds]), walking_threshold=0.05,
        )
        # Same 0.10 rad deviation is penalized much more tightly at rest than while walking.
        self.assertLess(r[0].item(), 0.05)
        self.assertGreater(r[1].item(), 0.50)

    def test_capsule_clearance_includes_radius_and_tilted_end(self):
        centers = torch.tensor([[[[0., 0., .055]], [[0., 0., .04]]]])
        axes = torch.tensor([[[[.8, 0., .6]], [[1., 0., 0.]]]])
        sizes = torch.tensor([[[.01, .05]], [[.01, .05]]])
        zeros = torch.zeros(1, 2, 3)
        angular = zeros.clone()
        angular[0, 0, 1] = 1.
        clearance, speed = sole_kinematics(centers, axes, sizes, centers.squeeze(-2), zeros,
                                           angular, torch.tensor([[.005]]))
        torch.testing.assert_close(clearance, torch.tensor([[.01, .025]]))
        torch.testing.assert_close(speed, torch.tensor([[.04, 0.]]))

    def test_replay_preserves_pre_gait_task_and_checks_new_config(self):
        old = {"reward": {"old": 1}}
        current = {**old, "mjlab_gait": {"clearance_weight": 2.0}, "mjlab_posture": {"torso_upright": {"weight": 2.0}}}
        self.assertFalse(replay_gait_enabled(old, current, {}))
        self.assertFalse(replay_gait_enabled(None, current, {"settle_task_revision": 2}))
        self.assertTrue(replay_gait_enabled(current, current, {"settle_task_revision": 7}))
        self.assertTrue(replay_gait_enabled(None, current, {"settle_task_revision": 7}))
        with self.assertRaisesRegex(ValueError, "mjlab_gait"):
            replay_gait_enabled({**old, "mjlab_gait": {"clearance_weight": 3.}}, current, {})
        with self.assertRaisesRegex(ValueError, "mjlab_posture"):
            replay_gait_enabled({**old, "mjlab_gait": {"clearance_weight": 2.0}, "mjlab_posture": {"torso_upright": {"weight": 1.0}}}, current, {})

    def test_official_torso_upright_and_ang_vel_regularization(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "gentle_mjlab/env_cfg.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "regularization")
        task = SimpleNamespace(torso_idx_asset=1, foot_asset_ids=[2, 3],
                               _heading_error=lambda: torch.tensor([[0.0], [math.pi / 4.]]))
        namespace = {"torch": torch, "quat_apply_inverse": quat_apply_inverse, "get_task": lambda env: task}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "env_cfg.py", "exec"), namespace)
        reg = namespace["regularization"]
        half30 = math.radians(30.) / 2.
        quats = torch.tensor([
            [[1., 0., 0., 0.], [1., 0., 0., 0.]],
            [[1., 0., 0., 0.], [math.cos(half30), 0., math.sin(half30), 0.]],
        ])
        ang_vel = torch.tensor([
            [[0., 0., 0.], [0., 0., 5.]],
            [[0., 0., 0.], [1., 2., 5.]],
        ])
        # Env 0: feet 0.22 m apart (hip width -> 0 penalty); Env 1: feet 0.08 m apart (0.10 m deficit -> -1.0).
        body_pos = torch.tensor([
            [[0., 0., 0.], [0., 0., 0.], [0., 0.11, 0.], [0., -0.11, 0.]],
            [[0., 0., 0.], [0., 0., 0.], [0., 0.04, 0.], [0., -0.04, 0.]],
        ])
        root_quat = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]])
        robot = SimpleNamespace(data=SimpleNamespace(
            body_link_quat_w=quats, body_link_ang_vel_w=ang_vel,
            body_link_pos_w=body_pos, root_link_quat_w=root_quat,
        ))
        self_sensor = SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[0], [2]])))
        env = SimpleNamespace(num_envs=2, device="cpu", scene={
            "robot": robot, "feet_ground_contact": None, "self_collision": self_sensor,
        })
        torch.testing.assert_close(reg(env, "torso_upright"), torch.tensor([1.0, math.exp(-0.25 / 0.2)]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reg(env, "torso_ang_vel"), torch.tensor([0.0, -5.0]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reg(env, "heading_error"), torch.tensor([0.0, -(math.pi / 4.) ** 2]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reg(env, "feet_min_distance", min_width_m=0.18), torch.tensor([0.0, -1.0]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reg(env, "self_collisions"), torch.tensor([0.0, -1.0]), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
