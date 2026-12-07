"""CPU checks for the settle posture rewards and executed target timing."""
import abc
import ast
import math
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_rewards():
    # Use the production methods without starting an Isaac application.
    scope = dict(torch=torch, abc=abc, math=math)
    dependencies = [
        ("active_adaptation/utils/math.py", "quat_apply_inverse"),
        ("active_adaptation/envs/mdp/rewards/locomotion.py", "Reward"),
    ]
    for path, name in dependencies:
        tree = ast.parse((ROOT / path).read_text())
        node = next(item for item in tree.body if getattr(item, "name", None) == name)
        node.decorator_list = []
        exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), scope)
    path = "active_adaptation/envs/mdp/rewards/settle_posture.py"
    tree = ast.parse((ROOT / path).read_text())
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, path, "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in scope["__all__"]})


REWARDS = load_rewards()


def orientation(axis, degrees):
    q = torch.zeros(4)
    angle = math.radians(degrees) / 2.0
    q[0], q[axis + 1] = math.cos(angle), math.sin(angle)
    return q


def fixture():
    joints = ["left_hip_yaw_joint", "left_hip_roll_joint", "right_hip_yaw_joint",
              "right_hip_roll_joint", "left_ankle_pitch_joint", "left_wrist_roll_joint"]
    bodies = ["pelvis", "right_ankle_roll_link", "torso_link", "left_ankle_roll_link"]
    q = orientation(axis=2, degrees=0)
    data = SimpleNamespace(
        joint_pos=torch.zeros(2, len(joints)), joint_pos_target=torch.zeros(2, len(joints)),
        body_quat_w=q.repeat(2, 4, 1), root_quat_w=q.repeat(2, 1),
        root_ang_vel_w=torch.zeros(2, 3), body_ang_vel_w=torch.zeros(2, 4, 3),
    )
    asset = SimpleNamespace(
        joint_names=joints, body_names=bodies, data=data,
        find_joints=lambda pattern: ([i for i, name in enumerate(joints) if re.fullmatch(pattern, name)], []),
    )
    held_reference = torch.zeros(2, 3)
    command = SimpleNamespace(
        asset=asset, moving_speed_threshold=0.01, init_joint_pos=torch.zeros_like(data.joint_pos),
        root_vel_ref_w=torch.full((2, 3), 0.22),
        _reward_value=lambda name, default: held_reference,
    )
    sensor = SimpleNamespace(body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                             data=SimpleNamespace(current_contact_time=torch.zeros(2, 2)))
    env = SimpleNamespace(command_manager=command, num_envs=2, device="cpu", step_dt=0.02,
                          decimation=4, scene={"contact_forces": sensor})
    return env, data, held_reference, sensor.data


class SettlePostureTests(unittest.TestCase):
    def test_stance_rewards_use_executed_reference_and_fade_before_walking(self):
        env, data, reference, _ = fixture()
        hip = REWARDS.settle_hip_stance(env, weight=1.0)
        foot = REWARDS.settle_foot_heading(env, weight=1.0)
        data.joint_pos[:, 0] = math.radians(30)
        data.body_quat_w[:, 3] = orientation(axis=2, degrees=30)
        reference[1, 0] = 0.035
        for reward in (hip, foot):
            values = reward.compute()
            self.assertLess(values[0].item(), 0.0)
            torch.testing.assert_close(values[1], 0.5 * values[0])
            reference[1, 0] = 0.22
            self.assertAlmostEqual(reward.compute()[1].item(), 0.0)
            reference[1, 0] = 0.035

    def test_heading_wrap_and_contact_sensor_order(self):
        env, data, _, sensor = fixture()
        foot = REWARDS.settle_foot_heading(env, weight=1.0)
        data.root_quat_w[:] = orientation(axis=2, degrees=179)
        data.body_quat_w[:] = orientation(axis=2, degrees=-179)
        data.body_ang_vel_w[:, 3, 2] = 1.0
        self.assertTrue((foot.compute() == 0).all())
        sensor.current_contact_time[0, 0] = 1.0  # left foot, articulation index 3
        self.assertLess(foot.compute()[0].item(), 0.0)
        self.assertEqual(foot.compute()[1].item(), 0.0)

    def test_torso_leans_within_walking_tolerance_and_uses_relative_rate(self):
        env, data, reference, _ = fixture()
        torso = REWARDS.settle_torso_stability(env, weight=1.0)
        data.body_quat_w[:, 2] = orientation(axis=1, degrees=6)
        reference[1, 0] = 0.22
        self.assertLess(torso.compute()[0].item(), 0.0)
        self.assertEqual(torso.compute()[1].item(), 0.0)
        data.body_ang_vel_w[1, 2, 2] = 2.0
        data.root_ang_vel_w[1, 2] = 2.0
        self.assertEqual(torso.compute()[1].item(), 0.0)
        data.root_ang_vel_w[1, 2] = 0.0
        self.assertLess(torso.compute()[1].item(), 0.0)

    def test_target_rate_uses_final_substep_and_skips_first_after_partial_reset(self):
        env, data, _, _ = fixture()
        rate = REWARDS.settle_leg_target_rate(env, weight=1.0)
        rate.step(3)
        data.joint_pos_target[:, 4] = 0.4  # 20 rad/s at control rate
        data.joint_pos_target[:, 5] = 10.0  # arm is excluded
        rate.step(0)
        self.assertTrue((rate.compute() == 0).all())
        rate.reset(torch.tensor([0]))
        rate.step(3)
        self.assertEqual(rate.compute()[0].item(), 0.0)
        self.assertLess(rate.compute()[1].item(), 0.0)
        data.joint_pos_target[:, 4] += 0.1  # 5 rad/s is within the dead band
        data.joint_pos_target[:, 5] = -10.0
        rate.step(3)
        self.assertTrue((rate.compute() == 0).all())


if __name__ == "__main__":
    unittest.main()
