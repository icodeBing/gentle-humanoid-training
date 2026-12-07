"""Posture and executed-target regularization for G1 settle."""

import math

import torch

from active_adaptation.utils.math import quat_apply_inverse
from .locomotion import Reward


__all__ = [
    "settle_hip_stance",
    "settle_foot_heading",
    "settle_torso_stability",
    "settle_leg_target_rate",
]


def _stance_fraction(command):
    """Blend out the standing objective over the next 0.05 m/s of target speed."""
    reference = command._reward_value("velocity", command.root_vel_ref_w)
    speed = reference[:, :2].norm(dim=-1, keepdim=True)
    return 1.0 - ((speed - command.moving_speed_threshold) / 0.05).clamp(0.0, 1.0)


def _excess_cost(magnitude, tolerance, scale):
    """Bounded square with a dead band and a configurable scale."""
    return ((magnitude - tolerance) / scale).clamp(0.0, 1.0).square()


def _yaw(quaternion):
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))


class settle_hip_stance(Reward):
    """Bring hip yaw and roll back toward the nominal stance as movement ends."""

    def __init__(self, env, weight: float, yaw_tolerance_deg: float = 8.0,
                 roll_tolerance_deg: float = 6.0, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.command = env.command_manager
        self.asset = self.command.asset
        names = self.asset.joint_names
        self.joint_ids = [names.index(f"{side}_hip_{axis}_joint")
                          for side in ("left", "right") for axis in ("yaw", "roll")]
        self.tolerance = torch.tensor(
            [math.radians(yaw_tolerance_deg), math.radians(roll_tolerance_deg)] * 2,
            device=self.device,
        )

    def compute(self):
        position = self.asset.data.joint_pos[:, self.joint_ids]
        nominal = self.command.init_joint_pos[:, self.joint_ids]
        cost = _excess_cost((position - nominal).abs(), self.tolerance, math.radians(25.0))
        return -cost.mean(dim=-1, keepdim=True) * _stance_fraction(self.command)


class settle_foot_heading(Reward):
    """Keep the feet near the nominal heading relative to the pelvis at rest."""

    def __init__(self, env, weight: float, tolerance_deg: float = 10.0,
                 nominal_toe_out_deg: float = 0.0, planted_yaw_rate_rad_s: float = 0.3,
                 enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.command = env.command_manager
        self.asset = self.command.asset
        self.sensor = env.scene["contact_forces"]
        foot_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.foot_ids = [self.asset.body_names.index(name) for name in foot_names]
        self.sensor_ids = [self.sensor.body_names.index(name) for name in foot_names]
        self.tolerance = math.radians(tolerance_deg)
        self.planted_yaw_rate = planted_yaw_rate_rad_s
        # G1 link X points forward. Positive yaw points left in the pelvis frame.
        self.nominal_yaw = torch.tensor(
            [math.radians(nominal_toe_out_deg), -math.radians(nominal_toe_out_deg)],
            device=self.device,
        )

    def compute(self):
        data = self.asset.data
        error = _yaw(data.body_quat_w[:, self.foot_ids]) - _yaw(data.root_quat_w).unsqueeze(-1)
        error = error - self.nominal_yaw
        error = torch.atan2(error.sin(), error.cos()).abs()
        heading_cost = _excess_cost(error, self.tolerance, math.radians(30.0))
        # Discourage twisting a planted foot while allowing swing-foot reorientation.
        in_contact = self.sensor.data.current_contact_time[:, self.sensor_ids] > 0.0
        yaw_rate = data.body_ang_vel_w[:, self.foot_ids, 2].abs()
        swivel_cost = _excess_cost(yaw_rate, self.planted_yaw_rate, 1.5) * in_contact
        cost = 0.8 * heading_cost + 0.2 * swivel_cost
        return -cost.mean(dim=-1, keepdim=True) * _stance_fraction(self.command)


class settle_torso_stability(Reward):
    """Allow task-related lean while discouraging extra tilt and waist motion."""

    def __init__(self, env, weight: float, roll_tolerance_deg: float = 4.0,
                 standing_pitch_tolerance_deg: float = 4.0, moving_pitch_tolerance_deg: float = 7.0,
                 relative_rate_tolerance_rad_s: float = 0.9, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.command = env.command_manager
        self.asset = self.command.asset
        self.torso_id = self.asset.body_names.index("torso_link")
        self.world_up = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, -1)
        self.roll_tolerance = math.radians(roll_tolerance_deg)
        self.standing_pitch_tolerance = math.radians(standing_pitch_tolerance_deg)
        self.moving_pitch_tolerance = math.radians(moving_pitch_tolerance_deg)
        self.rate_tolerance = relative_rate_tolerance_rad_s

    def compute(self):
        data = self.asset.data
        up_in_torso = quat_apply_inverse(data.body_quat_w[:, self.torso_id], self.world_up)
        x, y, z = up_in_torso.split(1, dim=-1)
        roll = torch.atan2(y, z).abs()
        pitch = torch.atan2(-x, torch.hypot(y, z)).abs()
        pitch_tolerance = self.moving_pitch_tolerance + _stance_fraction(self.command) * (
            self.standing_pitch_tolerance - self.moving_pitch_tolerance
        )
        tilt_scale = math.radians(12.0)
        roll_cost = _excess_cost(roll, self.roll_tolerance, tilt_scale)
        pitch_cost = _excess_cost(pitch, pitch_tolerance, tilt_scale)
        relative_rate = data.body_ang_vel_w[:, self.torso_id] - data.root_ang_vel_w
        rate_cost = _excess_cost(relative_rate.norm(dim=-1, keepdim=True), self.rate_tolerance, 2.0)
        return -(0.4 * roll_cost + 0.4 * pitch_cost + 0.2 * rate_cost)


class settle_leg_target_rate(Reward):
    """Penalize rapid changes of the executed leg targets at control rate."""

    def __init__(self, env, weight: float, tolerance_rad_s: float = 8.0,
                 scale_rad_s: float = 20.0, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.asset = env.command_manager.asset
        self.joint_ids, _ = self.asset.find_joints(r"(left|right)_(hip_.*|knee|ankle_.*)_joint")
        if not self.joint_ids:
            raise ValueError("settle_leg_target_rate requires leg joints")
        if not math.isfinite(scale_rad_s) or scale_rad_s <= 0.0:
            raise ValueError("settle_leg_target_rate scale_rad_s must be positive and finite")
        self.tolerance = tolerance_rad_s
        self.scale = scale_rad_s
        self.previous_target = torch.zeros(self.num_envs, len(self.joint_ids), device=self.device)
        self.has_previous = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self.cost = torch.zeros_like(self.has_previous, dtype=torch.float)

    def step(self, substep: int):
        # Reward pre-step callbacks run after the action manager writes the target.
        if substep == self.env.decimation - 1:
            target = self.asset.data.joint_pos_target[:, self.joint_ids]
            rate = (target - self.previous_target).abs() / self.env.step_dt
            cost = _excess_cost(rate, self.tolerance, self.scale)
            # Keep ankle spikes visible even if the remaining joints move slowly.
            joint_cost = 0.5 * (cost.mean(dim=-1, keepdim=True) + cost.amax(dim=-1, keepdim=True))
            self.cost.copy_(joint_cost * self.has_previous)
            self.previous_target.copy_(target)
            self.has_previous.fill_(True)

    def reset(self, env_ids):
        self.has_previous[env_ids] = False
        self.cost[env_ids] = 0.0

    def compute(self):
        return -self.cost
