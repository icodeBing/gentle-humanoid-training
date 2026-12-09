"""Verify that the gait reward distinguishes sliding, stepping and hopping."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from gentle_mjlab.compat import quat_apply_inverse
from gentle_mjlab.gait_reward import gait_terms, sole_kinematics
from gentle_mjlab.replay import replay_gait_enabled


class GaitRewardTests(unittest.TestCase):
    def test_only_supported_directional_swing_earns_reward(self):
        # 0: dragging both feet; 1: full forward swing while moving;
        # 2: flight (both feet unloaded); 3: backward swing while moving;
        # 4: initiating forward swing from rest (startup floor);
        # 5: reversing root while swinging; 6: stationary command.
        n = 7
        x = torch.tensor([.22, 0.])
        target = x.repeat(n, 1)
        target[-1] = 0.
        root = x.repeat(n, 1)
        root[4] = 0.
        root[5] = torch.tensor([-.06, 0.])
        foot_speed = torch.zeros(n, 2, 3)
        foot_speed[0, :, :2] = x  # Feet drag at the same speed as the torso.
        foot_speed[1:, 0, :2] = x * 2
        foot_speed[3, 0, :2] = -x * 2
        clearance = torch.tensor([[0., 0.], [.06, 0.], [.06, .06], [.06, 0.],
                                  [.06, 0.], [.06, 0.], [.06, 0.]])
        load = torch.tensor([[.5, .5], [0., 1.], [0., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
        contact = load > 0
        slip_speed = torch.tensor([[.22, .22], [.44, 0.], [.44, 0.], [.44, 0.],
                                   [.44, 0.], [.44, 0.], [.44, .22]])
        swing, slip, flight, air_time, high_lift, _, _ = gait_terms(
            target, root, foot_speed, clearance, slip_speed, load, contact, torch.ones(n, 1),
            .01, .08, .06, .05)
        torch.testing.assert_close(swing[:, 0], torch.tensor([0., .90, 0., 0., .315, 0., 0.]))
        torch.testing.assert_close(slip[:, 0], torch.tensor([-8., 0., 0., 0., 0., 0., 0.]))
        torch.testing.assert_close(flight[:, 0], torch.tensor([0., 0., -1., 0., 0., 0., 0.]))
        torch.testing.assert_close(air_time[:, 0], torch.zeros(n))
        torch.testing.assert_close(high_lift[:, 0], torch.zeros(n))

    def test_upward_unloaded_foot_gets_small_lift_before_clearance(self):
        target = torch.tensor([[.22, 0.]]).expand(4, -1)
        root = target.clone()
        root[2] = 0.
        root[3] = torch.tensor([-.06, 0.])
        feet = torch.tensor([[[.22, 0., .12], [0., 0., 0.]]]).expand(4, -1, -1)
        load = torch.tensor([[0., 1.], [0., 0.], [0., 1.], [0., 1.]])
        swing, _, _, _, _, _, _ = gait_terms(
            target, root, feet, torch.full((4, 2), .015), torch.zeros(4, 2), load, load > 0,
            torch.ones(4, 1), .01, .08, .06, .05)
        torch.testing.assert_close(swing[:, 0], torch.tensor([.10, 0., .035, 0.]))

    def test_peaked_clearance_and_high_lift_penalize_flamingo_kick(self):
        # 0: optimal 6 cm swing; 1: excessive 21 cm frog/flamingo kick.
        x = torch.tensor([.22, 0.])
        target = x.repeat(2, 1)
        root = x.repeat(2, 1)
        feet = torch.tensor([[[.44, 0., 0.], [0., 0., 0.]]]).expand(2, -1, -1)
        clearance = torch.tensor([[.06, 0.], [.21, 0.]])
        load = torch.tensor([[0., 1.], [0., 1.]])
        swing, _, _, _, high_lift, _, _ = gait_terms(
            target, root, feet, clearance, torch.zeros(2, 2), load, load > 0,
            torch.ones(2, 1), .01, .08, .06, .05, clearance_min=.015, clearance_max=.11)
        self.assertGreater(swing[0, 0].item(), .85)
        self.assertLess(swing[1, 0].item(), .01)
        torch.testing.assert_close(high_lift[:, 0], torch.tensor([0., -4.]))

    def test_air_time_penalizes_shuffling_and_caps_long_holds(self):
        # 0: 0.05s shuffling step (penalized); 1: 0.35s long hold (capped at +0.12);
        # 2: 0.30s marching in place (zero positive); 3: stationary command (zero).
        n = 4
        x = torch.tensor([.22, 0.])
        target = x.repeat(n, 1)
        target[3] = 0.
        root = x.repeat(n, 1)
        root[2] = 0.
        feet = torch.zeros(n, 2, 3)
        clearance = torch.zeros(n, 2)
        load = torch.full((n, 2), .5)
        touchdown = torch.tensor([[True, False]] * n)
        last_air = torch.tensor([[.05, 0.], [.35, 0.], [.30, 0.], [.05, 0.]])
        _, _, _, air_time, _, _, _ = gait_terms(
            target, root, feet, clearance, torch.zeros(n, 2), load, load > 0,
            torch.ones(n, 1), .01, .08, .06, .05,
            touchdown=touchdown, last_air_time=last_air, clearance_min=.015, air_time_min=.15)
        torch.testing.assert_close(air_time[:, 0], torch.tensor([-.10, .12, 0., 0.]))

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
        current = {**old, "mjlab_gait": {"swing_weight": 4.0}, "mjlab_posture": {"torso_upright": {"weight": 4.0}}}
        self.assertFalse(replay_gait_enabled(old, current, {}))
        self.assertFalse(replay_gait_enabled(None, current, {"settle_task_revision": 2}))
        self.assertTrue(replay_gait_enabled(current, current, {"settle_task_revision": 4}))
        self.assertTrue(replay_gait_enabled(None, current, {"settle_task_revision": 4}))
        with self.assertRaisesRegex(ValueError, "mjlab_gait"):
            replay_gait_enabled({**old, "mjlab_gait": {"swing_weight": 3.}}, current, {})
        with self.assertRaisesRegex(ValueError, "mjlab_posture"):
            replay_gait_enabled({**old, "mjlab_gait": {"swing_weight": 4.0}, "mjlab_posture": {"torso_upright": {"weight": 1.0}}}, current, {})

    def test_torso_upright_and_waist_posture_penalties(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "gentle_mjlab/env_cfg.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "regularization")
        task = SimpleNamespace(torso_idx_asset=1)
        namespace = {"torch": torch, "quat_apply_inverse": quat_apply_inverse, "get_task": lambda env: task}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "env_cfg.py", "exec"), namespace)
        reg = namespace["regularization"]
        # Env 0: upright torso, neutral waist; Env 1: 30 deg pitch torso, bent waist.
        half = math.radians(30.) / 2.
        quats = torch.tensor([
            [[1., 0., 0., 0.], [1., 0., 0., 0.]],
            [[1., 0., 0., 0.], [math.cos(half), 0., math.sin(half), 0.]],
        ])
        joint_pos = torch.tensor([[0., 0., 0., 0., 0., 0.], [0.5, 0.3, -0.4, 0.6, 0.4, -0.2]])
        default_pos = torch.zeros_like(joint_pos)
        robot = SimpleNamespace(
            joint_names=("left_hip_pitch_joint", "waist_roll_joint", "waist_pitch_joint",
                         "left_hip_roll_joint", "left_hip_yaw_joint", "left_ankle_roll_joint"),
            data=SimpleNamespace(body_link_quat_w=quats, joint_pos=joint_pos, default_joint_pos=default_pos),
        )
        env = SimpleNamespace(num_envs=2, device="cpu", scene={"robot": robot, "feet_ground_contact": None})
        torch.testing.assert_close(reg(env, "torso_upright"), torch.tensor([0., -0.25]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reg(env, "waist_posture"), torch.tensor([0., -(0.3**2 + 0.4**2)]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            reg(env, "leg_alignment"),
            torch.tensor([0., -(0.5 * 0.6**2 + 0.4**2 + 0.2**2)]),
            atol=1e-5, rtol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
