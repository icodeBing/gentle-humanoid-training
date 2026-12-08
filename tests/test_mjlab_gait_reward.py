"""Verify that the gait reward distinguishes sliding, stepping and hopping."""

import unittest

import torch

from gentle_mjlab.gait_reward import gait_terms, sole_kinematics
from gentle_mjlab.replay import replay_gait_enabled


class GaitRewardTests(unittest.TestCase):
    def test_only_supported_directional_swing_earns_reward(self):
        # Five equal-speed cases, then a stationary-command case.
        n = 6
        x = torch.tensor([.22, 0.])
        target = x.repeat(n, 1)
        target[-1] = 0.
        root = x.repeat(n, 1)
        root[4] = 0.
        foot_speed = torch.zeros(n, 2, 3)
        foot_speed[0, :, :2] = x  # Feet drag at the same speed as the torso.
        foot_speed[1:, 0, :2] = x * 2
        foot_speed[3, 0, :2] = -x * 2
        clearance = torch.tensor([[0., 0.], [.035, 0.], [.035, .035], [.035, 0.],
                                  [.035, 0.], [.035, 0.]])
        load = torch.tensor([[.5, .5], [0., 1.], [0., 0.], [0., 1.], [0., 1.], [0., 1.]])
        contact = load > 0
        slip_speed = torch.tensor([[.22, .22], [.44, 0.], [.44, 0.], [.44, 0.],
                                   [.44, 0.], [.44, .22]])
        swing, slip, flight, _, _ = gait_terms(
            target, root, foot_speed, clearance, slip_speed, load, contact, torch.ones(n, 1),
            .01, .08, .035, .10)
        torch.testing.assert_close(swing[:, 0], torch.tensor([0., .8, 0., 0., 0., 0.]))
        torch.testing.assert_close(slip[:, 0], torch.tensor([-8., 0., 0., 0., 0., 0.]))
        torch.testing.assert_close(flight[:, 0], torch.tensor([0., 0., -1., 0., 0., 0.]))

    def test_upward_unloaded_foot_gets_partial_reward_before_clearance(self):
        target = torch.tensor([[.22, 0.]]).expand(3, -1)
        root = target.clone()
        root[2] = 0.
        feet = torch.tensor([[[.22, 0., .12], [0., 0., 0.]]]).expand(3, -1, -1)
        load = torch.tensor([[0., 1.], [0., 0.], [0., 1.]])
        swing, _, _, _, _ = gait_terms(
            target, root, feet, torch.zeros(3, 2), torch.zeros(3, 2), load, load > 0,
            torch.ones(3, 1), .01, .08, .035, .10)
        torch.testing.assert_close(swing[:, 0], torch.tensor([.2, 0., 0.]))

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
        current = {**old, "mjlab_gait": {"swing_weight": 2.5}}
        self.assertFalse(replay_gait_enabled(old, current, {}))
        self.assertFalse(replay_gait_enabled(None, current, {"settle_task_revision": 2}))
        self.assertTrue(replay_gait_enabled(current, current, {"settle_task_revision": 3}))
        self.assertTrue(replay_gait_enabled(None, current, {"settle_task_revision": 3}))
        with self.assertRaisesRegex(ValueError, "mjlab_gait"):
            replay_gait_enabled({**old, "mjlab_gait": {"swing_weight": 3.}}, current, {})


if __name__ == "__main__":
    unittest.main()
