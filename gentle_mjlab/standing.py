# Synchronized task equations; backend interfaces live in compat.py.
"""Stationary whole-body compliance task.

This command keeps the useful part of GentleHumanoid's interaction model
(spring force -> hand admittance target) without requiring a motion dataset.
It also integrates a separate, bounded body-level velocity reference from the
net interaction force.  The latter is a task reference, not a force sensor.
"""

import math
import re

import torch

from .compat import Command, quat_apply, quat_apply_inverse
from .admittance import AdmittanceMassChain, clamp_norm


def _exp_error(error: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-error / max(float(sigma), 1e-6))


class StandingImpedanceCommand(Command):
    """Default-pose standing with compliant hand interaction and body yielding."""

    def __init__(
        self,
        env,
        max_force: float = 60.0,
        net_force_limit: float = 60.0,
        net_torque_limit: float = 35.0,
        compliance: bool = True,
        hand_offset: float = 0.20,
        hand_offset_range: tuple[float, float] | None = None,
        hand_offset_random_prob: float = 0.5,
        force_body_sampling: str = "independent",
        hand_stiffness_range: tuple[float, float] = (5.0, 250.0),
        safe_force_range: tuple[float, float] = (5.0, 15.0),
        force_time_range: tuple[int, int] = (100, 500),
        ramp_time_range: tuple[int, int] = (30, 80),
        body_mass: float = 35.0,
        body_damping: float = 45.0,
        body_vel_limit: float = 0.8,
        body_acc_limit: float = 2.0,
        drive_mass: float = 0.1,
        drive_damping: float = 2.0,
        drive_vel_limit: float = 4.0,
        drive_acc_limit: float = 1000.0,
        following_rewards: bool = False,
        hand_reference_limit: float | None = None,
        tracking_sigma: float = 0.10,
        moving_speed_threshold: float = 0.05,
        tracking_tolerance: float = 0.05,
        threshold_following: bool = False,
        constant_load_probability: float = 0.5,
        constant_excess_range: tuple[float, float] = (2.0, 20.0),
        load_curriculum_fraction: float = 0.25,
        student_train: bool = False,
        link_velocity_tracking: bool = False,
        focused_tracking: bool = False,
        active_position_sigma: float = 0.02,
        active_velocity_sigma: float = 0.15,
        displacement_scale_floor: float = 0.01,
        body_patterns: list[str] = [".*shoulder_yaw_link", ".*wrist_roll_link", ".*hand_mimic"],
        lower_joint_pattern: str = ".*(waist|hip|knee|ankle).*",
        heading_mode: str = "fixed",
        pure_axis_probability: float = 0.0,
        rc_yaw_rate_range: tuple[float, float] = (0.25, 0.80),
        rc_turn_in_place_probability: float = 0.20,
        rc_steer_while_pull_probability: float = 0.15,
        heading_turn_gain: float = 1.2,
        max_turn_yaw_rate: float = 0.80,
        backward_enter_deg: float = 125.0,
        backward_exit_deg: float = 105.0,
        turn_stepping_radius: float = 0.20,
        carry_pose_enabled: bool = False,
        carry_default_pose_prob: float = 0.25,
        carry_shoulder_pitch_range: tuple[float, float] = (-0.28, 0.12),
        carry_shoulder_roll_range: tuple[float, float] = (0.14, 0.26),
        carry_shoulder_yaw_range: tuple[float, float] = (-0.25, 0.20),
        carry_elbow_range: tuple[float, float] = (-0.12, 0.28),
        carry_wrist_roll_range: tuple[float, float] = (-0.60, 0.60),
        carry_wrist_pitch_range: tuple[float, float] = (-0.15, 0.15),
        anisotropic_admittance: bool = False,
        arm_z_stiffness: float = 600.0,
        arm_z_force_limit: float = 45.0,
        net_vertical_force_limit: float | None = None,
        dual_spring_height: bool = False,
        pelvis_drop_threshold: float = 0.0,
        leg_stiffness: float = 1200.0,
        pelvis_max_drop: float = 0.08,
        pelvis_height_alpha: float = 0.15,
        stand_height_sigma: float = 0.08,
        carry_load_enabled: bool = False,
        carry_async_vertical: bool = False,
        carry_vertical_load_prob: float = 0.65,
        carry_vertical_load_range: tuple[float, float] = (4.0, 40.0),
        carry_vertical_hold_range: tuple[int, int] = (100, 350),
        carry_vertical_ramp_range: tuple[int, int] = (20, 75),
        carry_vertical_fast_ramp_range: tuple[int, int] = (5, 15),
        carry_vertical_fast_ramp_prob: float = 0.30,
        carry_opposing_load_prob: float = 0.35,
        carry_opposing_force_range: tuple[float, float] = (3.0, 15.0),
        **kwargs,
    ):
        super().__init__(env)

        self.max_force = float(max_force)
        self.net_force_limit = torch.as_tensor(net_force_limit, device=self.device)
        self.net_torque_limit = torch.as_tensor(net_torque_limit, device=self.device)
        self.compliance = bool(compliance)
        self.hand_offset = float(hand_offset)
        self.hand_offset_range = None if hand_offset_range is None else tuple(float(x) for x in hand_offset_range)
        self.hand_offset_random_prob = float(hand_offset_random_prob)
        if self.hand_offset_range is not None and (
            len(self.hand_offset_range) != 2
            or not all(math.isfinite(x) for x in self.hand_offset_range)
            or not 0.0 <= self.hand_offset_range[0] <= self.hand_offset_range[1]
        ):
            raise ValueError("hand_offset_range must be two finite, ordered non-negative distances")
        if not 0.0 <= self.hand_offset_random_prob <= 1.0:
            raise ValueError("hand_offset_random_prob must be between zero and one")
        self.following_rewards = bool(following_rewards)
        self.link_velocity_tracking = bool(link_velocity_tracking)
        self.focused_tracking = bool(focused_tracking)
        self.active_position_sigma = float(active_position_sigma)
        self.active_velocity_sigma = float(active_velocity_sigma)
        self.displacement_scale_floor = float(displacement_scale_floor)
        if not all(math.isfinite(x) and x > 0 for x in (
            self.active_position_sigma, self.active_velocity_sigma, self.displacement_scale_floor
        )):
            raise ValueError("Focused tracking scales must be finite and positive")
        # Opt in through the new task config; old checkpoint configs keep their
        # original observations, reward semantics and replay dynamics.
        self.threshold_following = bool(threshold_following)
        self.constant_load_probability = float(constant_load_probability)
        self.constant_excess_range = tuple(float(x) for x in constant_excess_range)
        self.load_curriculum_fraction = float(load_curriculum_fraction)
        self.student_train = bool(student_train)
        self.load_curriculum_scale = 1.0 if student_train else 0.35
        if not 0 <= self.constant_load_probability <= 1:
            raise ValueError("constant_load_probability must be in [0, 1]")
        if (len(self.constant_excess_range) != 2
                or not all(math.isfinite(x) for x in self.constant_excess_range)
                or not 0 <= self.constant_excess_range[0] <= self.constant_excess_range[1]):
            raise ValueError("constant_excess_range must be finite, ordered and non-negative")
        if not math.isfinite(self.load_curriculum_fraction) or self.load_curriculum_fraction <= 0:
            raise ValueError("load_curriculum_fraction must be positive")
        if force_body_sampling not in {"independent", "balanced_hands"}:
            raise ValueError("Unknown force_body_sampling mode")
        self.force_body_sampling = force_body_sampling
        self.hand_reference_limit = hand_reference_limit
        if hand_reference_limit is not None and (not math.isfinite(hand_reference_limit) or hand_reference_limit <= 0):
            raise ValueError("hand_reference_limit must be finite and positive")
        self.tracking_sigma = float(tracking_sigma)
        self.moving_speed_threshold = float(moving_speed_threshold)
        self.tracking_tolerance = float(tracking_tolerance)
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.tracking_sigma, self.moving_speed_threshold, self.tracking_tolerance)):
            raise ValueError("Tracking scales and thresholds must be finite and positive")
        self.hand_stiffness_range = tuple(float(x) for x in hand_stiffness_range)
        self.safe_force_range = tuple(float(x) for x in safe_force_range)
        if not 5 <= self.safe_force_range[0] <= self.safe_force_range[1] <= 15:
            raise ValueError("safe_force_range must stay within 5..15 N")
        self.force_time_range = tuple(int(x) for x in force_time_range)
        self.ramp_time_range = tuple(int(x) for x in ramp_time_range)
        if heading_mode not in {"fixed", "follow_pull"}:
            raise ValueError(f"Unknown heading_mode: {heading_mode!r}")
        self.heading_mode = str(heading_mode)
        self.pure_axis_probability = float(pure_axis_probability)
        self.rc_yaw_rate_range = tuple(float(x) for x in rc_yaw_rate_range)
        self.rc_turn_in_place_probability = float(rc_turn_in_place_probability)
        self.rc_steer_while_pull_probability = float(rc_steer_while_pull_probability)
        self.heading_turn_gain = float(heading_turn_gain)
        self.max_turn_yaw_rate = float(max_turn_yaw_rate)
        self.backward_enter_deg = float(backward_enter_deg)
        self.backward_exit_deg = float(backward_exit_deg)
        self.turn_stepping_radius = float(turn_stepping_radius)
        self.body_mass = float(body_mass)
        self.body_damping = float(body_damping)
        self.body_vel_limit = float(body_vel_limit)
        self.body_acc_limit = float(body_acc_limit)

        # Optional collaborative carrying extensions (all default False to keep base settle untouched).
        self.carry_pose_enabled = bool(carry_pose_enabled)
        self.carry_default_pose_prob = float(carry_default_pose_prob)
        self.carry_shoulder_pitch_range = tuple(float(x) for x in carry_shoulder_pitch_range)
        self.carry_shoulder_roll_range = tuple(float(x) for x in carry_shoulder_roll_range)
        self.carry_shoulder_yaw_range = tuple(float(x) for x in carry_shoulder_yaw_range)
        self.carry_elbow_range = tuple(float(x) for x in carry_elbow_range)
        self.carry_wrist_roll_range = tuple(float(x) for x in carry_wrist_roll_range)
        self.carry_wrist_pitch_range = tuple(float(x) for x in carry_wrist_pitch_range)
        self.anisotropic_admittance = bool(anisotropic_admittance)
        self.arm_z_stiffness = float(arm_z_stiffness)
        self.arm_z_force_limit = float(arm_z_force_limit)
        self.net_vertical_force_limit = (
            self.net_force_limit
            if net_vertical_force_limit is None
            else torch.as_tensor(float(net_vertical_force_limit), device=self.device)
        )
        self.dual_spring_height = bool(dual_spring_height)
        self.pelvis_drop_threshold = float(pelvis_drop_threshold)
        self.leg_stiffness = float(leg_stiffness)
        self.pelvis_max_drop = float(pelvis_max_drop)
        self.pelvis_height_alpha = float(pelvis_height_alpha)
        self.stand_height_sigma = float(stand_height_sigma)
        self.carry_load_enabled = bool(carry_load_enabled)
        self.carry_async_vertical = bool(carry_async_vertical)
        self.carry_vertical_load_prob = float(carry_vertical_load_prob)
        self.carry_vertical_load_range = tuple(float(x) for x in carry_vertical_load_range)
        self.carry_vertical_hold_range = tuple(int(x) for x in carry_vertical_hold_range)
        self.carry_vertical_ramp_range = tuple(int(x) for x in carry_vertical_ramp_range)
        self.carry_vertical_fast_ramp_range = tuple(int(x) for x in carry_vertical_fast_ramp_range)
        self.carry_vertical_fast_ramp_prob = float(carry_vertical_fast_ramp_prob)
        self.carry_opposing_load_prob = float(carry_opposing_load_prob)
        self.carry_opposing_force_range = tuple(float(x) for x in carry_opposing_force_range)
        if not 0.0 <= self.carry_default_pose_prob <= 1.0:
            raise ValueError("carry_default_pose_prob must be in [0, 1]")
        if self.arm_z_stiffness <= 0.0 or self.arm_z_force_limit <= 0.0:
            raise ValueError("arm_z_stiffness and arm_z_force_limit must be positive")
        if (self.leg_stiffness <= 0.0 or self.pelvis_max_drop < 0.0
                or self.pelvis_drop_threshold < 0.0
                or not 0.0 < self.pelvis_height_alpha <= 1.0
                or self.stand_height_sigma <= 0.0):
            raise ValueError("Invalid dual-spring height parameters")
        if not (0.0 <= self.carry_vertical_load_prob <= 1.0
                and 0.0 <= self.carry_opposing_load_prob <= 1.0
                and 0.0 <= self.carry_vertical_fast_ramp_prob <= 1.0):
            raise ValueError("Carry load probabilities must be in [0, 1]")

        body_ids = [
            i for i, name in enumerate(self.asset.body_names)
            if any(re.match(pattern, name) for pattern in body_patterns)
        ]
        if not body_ids:
            raise ValueError(f"No interaction bodies matched {body_patterns}")
        self.force_apply_idx_asset = torch.tensor(body_ids, device=self.device, dtype=torch.long)
        self.num_force_bodies = len(body_ids)
        self.hand_force_indices = [j for j, i in enumerate(body_ids) if any(token in self.asset.body_names[i] for token in ("hand_mimic", "wrist_yaw_link"))]
        self.left_hand_force_idx = next((j for j in self.hand_force_indices if "left" in self.asset.body_names[body_ids[j]]), None)
        self.right_hand_force_idx = next((j for j in self.hand_force_indices if "right" in self.asset.body_names[body_ids[j]]), None)
        if force_body_sampling == "balanced_hands" and len(self.hand_force_indices) != 2:
            raise ValueError("balanced_hands sampling requires left and right hand bodies")
        if self.carry_load_enabled and (self.left_hand_force_idx is None or self.right_hand_force_idx is None):
            raise ValueError("carry_load_enabled requires identifiable left and right hand bodies")
        self.torso_idx_asset = next(
            (i for i, name in enumerate(self.asset.body_names) if re.match(".*torso.*|.*pelvis.*", name)),
            0,
        )
        self.lower_joint_ids = torch.tensor(
            [i for i, name in enumerate(self.asset.joint_names) if re.match(lower_joint_pattern, name)],
            device=self.device,
            dtype=torch.long,
        )

        shape = (self.num_envs, self.num_force_bodies, 3)
        self.nominal_hand_b = torch.zeros(shape, device=self.device)
        self.nominal_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.force_origin_b = torch.zeros(shape, device=self.device)
        self.force_dir_b = torch.zeros(shape, device=self.device)
        # Share the sampled distance across body points in an environment.
        self.force_offset = torch.full((self.num_envs, 1, 1), self.hand_offset, device=self.device)
        self.force_kp_nominal = torch.zeros(self.num_envs, self.num_force_bodies, 1, device=self.device)
        self.force_kp = torch.zeros(self.num_envs, self.num_force_bodies, 1, device=self.device)
        self.force_enable = torch.zeros(self.num_envs, self.num_force_bodies, 1, dtype=torch.bool, device=self.device)
        self._horiz_force_enable = torch.zeros_like(self.force_enable)
        self.force_timer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.force_ramp_timer = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.force_ramp_total = torch.ones(self.num_envs, dtype=torch.int32, device=self.device)
        self.force_ramping_down = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.force_scale = torch.zeros(self.num_envs, 1, device=self.device)
        self.safe_force_limit = torch.zeros(self.num_envs, 1, device=self.device)
        self.load_is_constant = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.constant_force_w = torch.zeros(shape, device=self.device)
        self.load_age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.load_ramp_steps = torch.ones_like(self.load_age)
        self.load_hold_steps = torch.ones_like(self.load_age)

        self.force_keypoint_b = torch.zeros(shape, device=self.device)
        self.force_keypoint_w = torch.zeros(shape, device=self.device)
        self.force_keypoint_vel_w = torch.zeros(shape, device=self.device)
        self.force_keypoint_w_prev = torch.zeros(shape, device=self.device)
        self.force_applied_w = torch.zeros(shape, device=self.device)
        self.force_applied_b = torch.zeros(shape, device=self.device)
        self.force_expected_w = torch.zeros(shape, device=self.device)
        self.force_expected_b = torch.zeros(shape, device=self.device)
        # Last external force actually used by the virtual integrator, before
        # its final substep. Unlike force_expected, this is not recomputed at
        # the final reference position. Populated only for explicit replay.
        self.force_interact_b = torch.zeros(shape, device=self.device)
        self.force_interact_w = torch.zeros(shape, device=self.device)
        self.force_drive_b = torch.zeros(shape, device=self.device)
        self.force_drive_w = torch.zeros(shape, device=self.device)
        self.force_pos_delta = torch.zeros(shape, device=self.device)
        self.force_apply_buffer = torch.zeros(self.num_envs, self.asset.num_bodies, 3, device=self.device)
        self.torque_apply_buffer = torch.zeros_like(self.force_apply_buffer)
        self.force_apply_world = True

        self.root_vel_ref_w = torch.zeros(self.num_envs, 3, device=self.device)
        # Known physical load at the START of the next control interval. This
        # must not be confused with the spring evaluated at the virtual hand.
        self.follow_input_force_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.follow_excess_force_w = torch.zeros_like(self.follow_input_force_w)
        self.root_pos_ref_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.root_height_ref = torch.zeros(self.num_envs, 1, device=self.device)
        self.base_root_height_ref = torch.zeros(self.num_envs, 1, device=self.device)
        self.heading_ref_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_ref_w[:, 0] = 1.0
        self.hold_heading_w = self.heading_ref_w.clone()
        self.rc_yaw_rate = torch.zeros(self.num_envs, device=self.device)
        self.rc_yaw_rate_active = torch.zeros(self.num_envs, device=self.device)
        self.target_yaw_rate = torch.zeros(self.num_envs, device=self.device)
        self.pull_angle_error = torch.zeros(self.num_envs, device=self.device)
        self.rc_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.backward_mode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.turn_align_mode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.eval_rc_yaw_rate: float | None = None
        self.metric_sums = torch.zeros(16, device=self.device)
        self.threshold_metric_sums = torch.zeros(6, device=self.device)
        self.carry_metric_sums = torch.zeros(6, device=self.device)
        self.carry_vertical_force_w = torch.zeros(shape, device=self.device)
        self.carry_opposing_force_b = torch.zeros(shape, device=self.device)
        self.vert_age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.vert_ramp_steps = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.vert_hold_steps = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.vert_start_force_w = torch.zeros(shape, device=self.device)
        self.vert_target_force_w = torch.zeros(shape, device=self.device)
        self.vert_current_force_w = torch.zeros(shape, device=self.device)
        self.carry_pose_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.eval_carry_pose: str | None = None
        self.eval_carry_vertical_n: float = 0.0
        self.eval_carry_opposing_n: float = 0.0
        self.target_joint_pos = self.init_joint_pos.expand(self.num_envs, -1).clone()
        jmap = {name: i for i, name in enumerate(self.asset.joint_names)}
        self._carry_arm_joints = {
            key: (jmap.get(f"left_{key}_joint"), jmap.get(f"right_{key}_joint"))
            for key in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
        }
        self._carry_arm_joint_ids = torch.tensor(
            [idx for pair in self._carry_arm_joints.values() for idx in pair if idx is not None],
            device=self.device, dtype=torch.long,
        )
        self.contact_sensor = None
        self.foot_asset_ids = []
        self.foot_sensor_ids = []
        if self.following_rewards:
            self.contact_sensor = self.env.scene["contact_forces"]
            self.foot_asset_ids, _ = self.asset.find_bodies(".*ankle_roll_link")
            self.foot_sensor_ids, _ = self.contact_sensor.find_bodies(".*ankle_roll_link")
            if len(self.foot_asset_ids) != 2 or len(self.foot_sensor_ids) != 2:
                raise ValueError("Following rewards require two ankle contact bodies")
        self.joint_pos_boot_protect = self.init_joint_pos.clone()
        self._cum_error = torch.zeros(self.num_envs, 3, device=self.device)
        self._reward_reference = {}
        self.focused_metric_sums = torch.zeros(8, device=self.device)
        self._reward_reference_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.skip_ref = True
        # Optional deterministic schedule used only by evaluation replay.
        self.eval_force_schedule = None
        self.eval_force_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.eval_spring_k = None
        self.eval_spring_offset = None
        self.eval_max_force = None
        self.eval_safe_force = None
        self.eval_direction_b = None
        self.eval_stable_magnitude = None
        self.eval_stable_direction_w = None
        self.eval_force_body_mask = torch.ones(
            self.num_force_bodies, dtype=torch.bool, device=self.device
        )

        self.admit = AdmittanceMassChain(
            num_envs=self.num_envs,
            num_points=self.num_force_bodies,
            dt=self.env.physics_dt,
            mixed_loop_steps=1,
            device=self.device,
            mass=drive_mass,
            damping=drive_damping,
            vel_clip=drive_vel_limit,
            acc_clip=drive_acc_limit,
        )

    @property
    def dual_spring_alpha_z(self) -> float:
        """Series dual-spring pelvis participation weight alpha_z = k_z / (k_z + k_leg)."""
        return self.arm_z_stiffness / (self.arm_z_stiffness + self.leg_stiffness)

    CARRY_POSE_PRESETS = {
        "default": None,
        "nominal": {"shoulder_pitch": -0.10, "shoulder_roll": 0.16, "shoulder_yaw": 0.00, "elbow": 0.05, "wrist_roll": 0.00, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "low":     {"shoulder_pitch":  0.10, "shoulder_roll": 0.18, "shoulder_yaw": 0.00, "elbow": 0.25, "wrist_roll": 0.00, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "high":    {"shoulder_pitch": -0.28, "shoulder_roll": 0.16, "shoulder_yaw": 0.00, "elbow": -0.12, "wrist_roll": 0.00, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "narrow":  {"shoulder_pitch": -0.10, "shoulder_roll": 0.14, "shoulder_yaw": -0.25, "elbow": 0.05, "wrist_roll": 0.45, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "wide":    {"shoulder_pitch": -0.10, "shoulder_roll": 0.24, "shoulder_yaw": 0.20, "elbow": 0.05, "wrist_roll": -0.35, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "clamp":   {"shoulder_pitch": -0.10, "shoulder_roll": 0.16, "shoulder_yaw": -0.20, "elbow": 0.05, "wrist_roll": 0.55, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "cradle":  {"shoulder_pitch": -0.10, "shoulder_roll": 0.16, "shoulder_yaw": 0.00, "elbow": 0.05, "wrist_roll": -0.55, "wrist_pitch": 0.00, "wrist_yaw": 0.00},
        "solo_under": {"shoulder_pitch": -0.77, "shoulder_roll": 0.17, "shoulder_yaw": -0.24, "elbow": 0.62, "wrist_roll": 0.95, "wrist_pitch": 0.22, "wrist_yaw": 0.00},
    }

    def set_eval_carry_pose(self, preset: str | None):
        if preset is not None and preset not in self.CARRY_POSE_PRESETS:
            raise ValueError(f"Unknown carry pose preset {preset!r}; choose from {sorted(self.CARRY_POSE_PRESETS)}")
        self.eval_carry_pose = preset

    def set_eval_carry_loads(self, vertical_n: float = 0.0, opposing_n: float = 0.0):
        """Overlay deterministic box vertical weight (-Z total) and bilateral opposing clamp (±Y per hand)."""
        if not (math.isfinite(vertical_n) and math.isfinite(opposing_n)) or vertical_n < 0.0 or opposing_n < 0.0:
            raise ValueError("Carry overlay forces must be finite and non-negative")
        if (vertical_n > 0.0 or opposing_n > 0.0) and (
            getattr(self, "left_hand_force_idx", None) is None or getattr(self, "right_hand_force_idx", None) is None
        ):
            raise ValueError("Carry overlay forces require identifiable left and right hand bodies")
        self.eval_carry_vertical_n = float(vertical_n)
        self.eval_carry_opposing_n = float(opposing_n)

    def _eval_carry_overlay_w(self):
        vert = getattr(self, "eval_carry_vertical_n", 0.0)
        opp = getattr(self, "eval_carry_opposing_n", 0.0)
        if vert <= 0.0 and opp <= 0.0:
            return None
        li, ri = self.left_hand_force_idx, self.right_hand_force_idx
        overlay = torch.zeros(self.num_envs, self.num_force_bodies, 3, device=self.device)
        if vert > 0.0:
            overlay[:, li, 2] = -0.5 * vert
            overlay[:, ri, 2] = -0.5 * vert
        if opp > 0.0:
            opp_b = torch.zeros_like(overlay)
            opp_b[:, li, 1] = opp
            opp_b[:, ri, 1] = -opp
            root_quat = self.asset.data.root_quat_w.unsqueeze(1)
            overlay = overlay + quat_apply(root_quat, opp_b)
        return overlay

    def sample_target_pose(self, env_ids: torch.Tensor):
        """Sample symmetric nominal upper-body pose for Plan B adjustable carry training."""
        base = self.init_joint_pos.expand(self.num_envs, -1)
        self.target_joint_pos[env_ids] = base[env_ids]
        self.carry_pose_active[env_ids] = False
        if not getattr(self, "carry_pose_enabled", False):
            return
        n = env_ids.numel()
        if n == 0:
            return
        preset = getattr(self, "eval_carry_pose", None)
        if preset is not None:
            spec = self.CARRY_POSE_PRESETS[preset]
            if spec is None:
                return
            self.carry_pose_active[env_ids] = True
            for key, val in spec.items():
                l_idx, r_idx = self._carry_arm_joints[key]
                sign = -1.0 if ("roll" in key or "yaw" in key) else 1.0
                if l_idx is not None:
                    self.target_joint_pos[env_ids, l_idx] = val
                if r_idx is not None:
                    self.target_joint_pos[env_ids, r_idx] = sign * val
            return
        use_carry = torch.rand(n, device=self.device) >= self.carry_default_pose_prob
        self.carry_pose_active[env_ids] = use_carry
        if not use_carry.any():
            return
        cids = env_ids[use_carry]
        m = cids.numel()
        ranges = {
            "shoulder_pitch": self.carry_shoulder_pitch_range,
            "shoulder_roll": self.carry_shoulder_roll_range,
            "shoulder_yaw": self.carry_shoulder_yaw_range,
            "elbow": self.carry_elbow_range,
            "wrist_roll": self.carry_wrist_roll_range,
            "wrist_pitch": self.carry_wrist_pitch_range,
            "wrist_yaw": (0.0, 0.0),
        }
        for key, (lo, hi) in ranges.items():
            l_idx, r_idx = self._carry_arm_joints[key]
            sign = -1.0 if ("roll" in key or "yaw" in key) else 1.0
            vals = torch.empty(m, device=self.device).uniform_(lo, hi)
            if l_idx is not None:
                self.target_joint_pos[cids, l_idx] = vals
            if r_idx is not None:
                self.target_joint_pos[cids, r_idx] = sign * vals

    def _current_hand_b(self) -> torch.Tensor:
        root_pos = self.asset.data.root_pos_w.unsqueeze(1)
        root_quat = self.asset.data.root_quat_w.unsqueeze(1)
        hand_pos = self.asset.data.body_pos_w[:, self.force_apply_idx_asset]
        return quat_apply_inverse(root_quat, hand_pos - root_pos)

    def _sample_force(self, env_ids: torch.Tensor):
        n = env_ids.numel()
        if self.eval_direction_b is None:
            direction = torch.randn(n, 1, 3, device=self.device)
            direction[..., 2] *= 0.35
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            direction = self.eval_direction_b.reshape(1, 1, 3).expand(n, 1, 3)
        direction = direction.expand(-1, self.num_force_bodies, -1)
        self.force_dir_b[env_ids] = direction
        self.force_offset[env_ids] = self._sample_offset(n)
        self.force_origin_b[env_ids] = self.nominal_hand_b[env_ids] + direction * self.force_offset[env_ids]
        if self.eval_spring_k is None:
            self.force_kp[env_ids] = torch.empty(n, self.num_force_bodies, 1, device=self.device).uniform_(*self.hand_stiffness_range)
        else:
            self.force_kp[env_ids] = self.eval_spring_k
        # Mask stiffness at reset as well, before the first physics step.
        self.force_kp[env_ids] *= self.eval_force_body_mask.reshape(1, -1, 1)
        self.force_kp_nominal[env_ids] = self.force_kp[env_ids]
        self.force_enable[env_ids] = self._sample_active_mask(n)
        self.force_timer[env_ids] = torch.randint(
            self.force_time_range[0], self.force_time_range[1] + 1, (n,),
            device=self.device, dtype=self.force_timer.dtype,
        )
        self.force_scale[env_ids] = 1.0
        if self.eval_safe_force is None:
            self.safe_force_limit[env_ids] = torch.empty(n, 1, device=self.device).uniform_(*self.safe_force_range)
        else:
            self.safe_force_limit[env_ids] = self.eval_safe_force
        if self.threshold_following:
            self.load_is_constant[env_ids] = torch.rand(n, device=self.device) < self.constant_load_probability
            self.load_age[env_ids] = 0
            self.load_ramp_steps[env_ids] = torch.randint(
                self.ramp_time_range[0], self.ramp_time_range[1] + 1, (n,), device=self.device)
            self.load_hold_steps[env_ids] = self.force_timer[env_ids].to(self.load_hold_steps.dtype)
            # Stratify the TOTAL planar load around safe, independent of the
            # number of active links: 1/3 below, 1/3 near, 1/3 clearly above.
            total = self._sample_constant_magnitude(self.safe_force_limit[env_ids])
            planar_b = direction[:, 0].clone()
            planar_b[:, 2] = 0.0
            planar_b /= planar_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            if self.eval_direction_b is None and self.pure_axis_probability > 0.0:
                axis_angles = planar_b.new_tensor([0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi])
                ang = axis_angles[torch.randint(0, 4, (n,), device=self.device)]
                pure_b = torch.stack((ang.cos(), ang.sin(), torch.zeros_like(ang)), dim=-1)
                use_pure = (torch.rand(n, 1, device=self.device) < self.pure_axis_probability)
                planar_b = torch.where(use_pure, pure_b, planar_b)
            planar_w = quat_apply(self.asset.data.root_quat_w[env_ids], planar_b)
            planar_w[:, 2] = 0.0
            planar_w /= planar_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            mask = self.force_enable[env_ids].to(total.dtype)
            count = mask.sum(dim=1).clamp_min(1.0)
            self.constant_force_w[env_ids] = planar_w.unsqueeze(1) * (total / count).unsqueeze(1) * mask
            # Mixed training starts unloaded and ramps in, including at reset.
            self.force_scale[env_ids] = 0.0

        self.rc_yaw_rate[env_ids] = 0.0
        random_sched = self.eval_force_schedule is None or self.eval_force_schedule["mode"] == "random"
        if self.heading_mode == "follow_pull" and random_sched:
            u_rc = torch.rand(n, device=self.device)
            turn_in_place = u_rc < self.rc_turn_in_place_probability
            steer_pull = (u_rc >= self.rc_turn_in_place_probability) & (
                u_rc < self.rc_turn_in_place_probability + self.rc_steer_while_pull_probability
            )
            has_rc = turn_in_place | steer_pull
            if has_rc.any():
                signs = torch.where(
                    torch.rand(n, device=self.device) < 0.5,
                    -torch.ones(n, device=self.device),
                    torch.ones(n, device=self.device),
                )
                lo_w, hi_w = self.rc_yaw_rate_range
                mags = torch.empty(n, device=self.device).uniform_(lo_w, hi_w)
                self.rc_yaw_rate[env_ids] = torch.where(has_rc, signs * mags, torch.zeros_like(mags))
            if turn_in_place.any():
                clear_load = turn_in_place & (torch.rand(n, device=self.device) < 0.70)
                if clear_load.any():
                    cids = env_ids[clear_load]
                    self.force_enable[cids] = False
                    self.force_kp[cids] = 0.0
                    self.constant_force_w[cids] = 0.0
                keep_light = turn_in_place & ~clear_load
                if keep_light.any():
                    lids = env_ids[keep_light]
                    self.load_is_constant[lids] = True
                    l_newtons = self.safe_force_limit[lids] * torch.empty(len(lids), 1, device=self.device).uniform_(0.2, 0.7)
                    l_mask = self.force_enable[lids].to(l_newtons.dtype)
                    l_dir = self.constant_force_w[lids].sum(dim=1)
                    l_dir = l_dir / l_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    self.constant_force_w[lids] = l_dir.unsqueeze(1) * (l_newtons / l_mask.sum(dim=1).clamp_min(1.0)).unsqueeze(1) * l_mask

        if getattr(self, "carry_load_enabled", False):
            if not getattr(self, "carry_async_vertical", False):
                self.carry_vertical_force_w[env_ids] = 0.0
            self.carry_opposing_force_b[env_ids] = 0.0
            if random_sched:
                # Only apply box vertical/opposing loads to environments in carry pose
                # (keeping the 25% default-pose fraction identical to baseline settle).
                eligible = self.carry_pose_active[env_ids] if getattr(self, "carry_pose_enabled", False) else torch.ones(n, dtype=torch.bool, device=self.device)
                li, ri = self.left_hand_force_idx, self.right_hand_force_idx
                # Additive vertical downward payload (when sync mode; async mode updates on its own clock).
                if not getattr(self, "carry_async_vertical", False):
                    use_vert = eligible & (torch.rand(n, device=self.device) < self.carry_vertical_load_prob)
                    if use_vert.any():
                        vids = env_ids[use_vert]
                        m = vids.numel()
                        v_lo, v_hi = self.carry_vertical_load_range
                        total_fz = (v_lo + (v_hi - v_lo) * torch.rand(m, device=self.device)) * self.load_curriculum_scale
                        split = torch.empty(m, device=self.device).uniform_(0.40, 0.60)
                        self.carry_vertical_force_w[vids, li, 2] = -total_fz * split
                        self.carry_vertical_force_w[vids, ri, 2] = -total_fz * (1.0 - split)
                        self.force_enable[vids, li, 0] = True
                        self.force_enable[vids, ri, 0] = True
                # Additive zero-net bilateral opposing clamp reaction (left +y, right -y in body frame).
                use_opp = eligible & (torch.rand(n, device=self.device) < self.carry_opposing_load_prob)
                if use_opp.any():
                    oids = env_ids[use_opp]
                    m = oids.numel()
                    o_lo, o_hi = self.carry_opposing_force_range
                    f_opp = (o_lo + (o_hi - o_lo) * torch.rand(m, device=self.device)) * self.load_curriculum_scale
                    self.carry_opposing_force_b[oids, li, 1] = f_opp
                    self.carry_opposing_force_b[oids, ri, 1] = -f_opp
                    self.force_enable[oids, li, 0] = True
                    self.force_enable[oids, ri, 0] = True
        self._horiz_force_enable[env_ids] = self.force_enable[env_ids]

    def _sample_vertical_segment(self, env_ids: torch.Tensor):
        """Sample an independent vertical-load transition for async carry training."""
        n = env_ids.numel()
        if n == 0:
            return
        self.vert_start_force_w[env_ids] = self.vert_current_force_w[env_ids]
        self.vert_target_force_w[env_ids] = 0.0
        self.vert_age[env_ids] = 0
        self.vert_hold_steps[env_ids] = torch.randint(
            self.carry_vertical_hold_range[0], self.carry_vertical_hold_range[1] + 1,
            (n,), device=self.device, dtype=self.vert_hold_steps.dtype,
        )
        slow_ramp = torch.randint(
            self.carry_vertical_ramp_range[0], self.carry_vertical_ramp_range[1] + 1,
            (n,), device=self.device, dtype=self.vert_ramp_steps.dtype,
        )
        fast_ramp = torch.randint(
            self.carry_vertical_fast_ramp_range[0], self.carry_vertical_fast_ramp_range[1] + 1,
            (n,), device=self.device, dtype=self.vert_ramp_steps.dtype,
        )
        use_fast = torch.rand(n, device=self.device) < self.carry_vertical_fast_ramp_prob
        self.vert_ramp_steps[env_ids] = torch.where(use_fast, fast_ramp, slow_ramp).clamp_min(1)

        random_sched = self.eval_force_schedule is None or self.eval_force_schedule["mode"] == "random"
        if not (self.carry_load_enabled and self.carry_async_vertical and random_sched):
            return
        eligible = (
            self.carry_pose_active[env_ids]
            if getattr(self, "carry_pose_enabled", False)
            else torch.ones(n, dtype=torch.bool, device=self.device)
        )
        use_vert = eligible & (torch.rand(n, device=self.device) < self.carry_vertical_load_prob)
        if not use_vert.any():
            return
        vids = env_ids[use_vert]
        m = vids.numel()
        v_lo, v_hi = self.carry_vertical_load_range
        th = self.pelvis_drop_threshold
        if v_lo < th < v_hi:
            # Stratify 25% below squat threshold (stiff upright) and 75% above (compliant squat).
            light = v_lo + (th - v_lo) * torch.rand(m, device=self.device)
            heavy = th + (v_hi - th) * torch.rand(m, device=self.device)
            total_fz = torch.where(torch.rand(m, device=self.device) < 0.25, light, heavy)
        else:
            total_fz = v_lo + (v_hi - v_lo) * torch.rand(m, device=self.device)
        total_fz = total_fz * self.load_curriculum_scale
        split = torch.empty(m, device=self.device).uniform_(0.40, 0.60)
        li, ri = self.left_hand_force_idx, self.right_hand_force_idx
        self.vert_target_force_w[vids, li, 2] = -total_fz * split
        self.vert_target_force_w[vids, ri, 2] = -total_fz * (1.0 - split)

    def _update_async_vertical(self):
        """Advance the independent vertical box-load timeline and interpolate smoothly."""
        if not (getattr(self, "carry_load_enabled", False) and getattr(self, "carry_async_vertical", False)):
            return
        self.vert_age += 1
        done = self.vert_age >= (self.vert_ramp_steps + self.vert_hold_steps)
        if done.any():
            self._sample_vertical_segment(done.nonzero(as_tuple=False).squeeze(-1))
        alpha = (self.vert_age.float() / self.vert_ramp_steps.float().clamp_min(1)).clamp(0.0, 1.0)
        alpha = alpha.reshape(-1, 1, 1)
        self.vert_current_force_w[:] = (
            self.vert_start_force_w + alpha * (self.vert_target_force_w - self.vert_start_force_w)
        )
        li, ri = self.left_hand_force_idx, self.right_hand_force_idx
        active_v = self.vert_current_force_w[:, [li, ri]].norm(dim=-1) > 0.1
        self.force_enable[:] = self._horiz_force_enable
        self.force_enable[:, li, 0] |= active_v[:, 0]
        self.force_enable[:, ri, 0] |= active_v[:, 1]

    def _sample_constant_magnitude(self, safe):
        regime = torch.rand_like(safe)
        u = torch.rand_like(safe)
        below = safe * (0.2 + 0.7 * u)
        near = safe * (0.9 + 0.2 * u)
        lo, hi = self.constant_excess_range
        above = safe + (lo + (hi - lo) * u) * self.load_curriculum_scale
        return torch.minimum(torch.where(regime < 1/3, below,
                             torch.where(regime < 2/3, near, above)), self.net_force_limit)

    def step_schedule(self, progress: float):
        if self.student_train:
            self.load_curriculum_scale = 1.0
        else:
            fraction = min(max(progress / self.load_curriculum_fraction, 0.0), 1.0)
            self.load_curriculum_scale = 0.35 + 0.65 * fraction

    def _sample_offset(self, n: int):
        offset = torch.full((n, 1, 1), self.hand_offset, device=self.device)
        if self.eval_spring_offset is not None:
            return offset.fill_(self.eval_spring_offset)
        if self.hand_offset_range is not None:
            sampled = torch.empty_like(offset).uniform_(*self.hand_offset_range)
            randomize = torch.rand(n, 1, 1, device=self.device) < self.hand_offset_random_prob
            offset = torch.where(randomize, sampled, offset)
        return offset

    def _sample_active_mask(self, n: int):
        active = torch.rand(n, self.num_force_bodies, 1, device=self.device) > 0.25
        if self.force_body_sampling == "balanced_hands":
            # Event mixture: 20% idle, 40% one hand, 20% both hands, and
            # 20% independently sampled upper-body contacts.
            choice = torch.rand(n, device=self.device)
            active[choice < 0.8] = False
            hand_ids = torch.as_tensor(self.hand_force_indices, device=self.device)
            selected_hand = hand_ids[torch.randint(0, 2, (n,), device=self.device)]
            row = torch.arange(n, device=self.device)
            single = (choice >= 0.2) & (choice < 0.6)
            active[row[single], selected_hand[single], 0] = True
            both = (choice >= 0.6) & (choice < 0.8)
            active[:, hand_ids, 0] |= both.unsqueeze(-1)
        else:
            active &= ~(torch.rand(n, 1, 1, device=self.device) < 0.25)
        return active & self.eval_force_body_mask.reshape(1, -1, 1)


    def force_reset(self, env_ids: torch.Tensor):
        self.force_applied_w[env_ids] = 0.0
        self.force_applied_b[env_ids] = 0.0
        self.force_expected_w[env_ids] = 0.0
        self.force_expected_b[env_ids] = 0.0
        self.force_interact_b[env_ids] = 0.0
        self.force_interact_w[env_ids] = 0.0
        self.force_keypoint_vel_w[env_ids] = 0.0
        self.force_keypoint_w_prev[env_ids] = 0.0
        self.force_enable[env_ids] = False
        self._horiz_force_enable[env_ids] = False
        self.force_ramping_down[env_ids] = False
        self.force_ramp_timer[env_ids] = 0
        self.vert_current_force_w[env_ids] = 0.0
        self.vert_start_force_w[env_ids] = 0.0
        self.vert_target_force_w[env_ids] = 0.0
        self.vert_age[env_ids] = 0
        self._sample_force(env_ids)
        if getattr(self, "carry_load_enabled", False) and getattr(self, "carry_async_vertical", False):
            self._sample_vertical_segment(env_ids)

    def reset(self, env_ids: torch.Tensor):
        self._cum_error[env_ids] = 0.0

    def set_eval_force_schedule(
        self,
        mode: str,
        start_s: float = 0.0,
        end_s: float | None = None,
        ramp_s: float = 0.0,
    ):
        """Set a deterministic force schedule for replay without changing training."""
        if mode not in {"random", "off", "spring", "on", "pulse", "stable"}:
            raise ValueError(f"Unknown evaluation force mode: {mode}")
        if start_s < 0.0 or ramp_s < 0.0:
            raise ValueError("Evaluation force times must be non-negative")
        if end_s is not None and end_s <= start_s:
            raise ValueError("Evaluation force end must be greater than start")
        self.eval_force_schedule = {
            "mode": mode,
            "start_s": float(start_s),
            "end_s": None if end_s is None else float(end_s),
            "ramp_s": float(ramp_s),
        }
        self.eval_force_step.zero_()

    def set_eval_stable_force(self, magnitude: float, direction: list[float]):
        """Set a constant WORLD-frame force in N per selected body.

        This is an evaluation load, not a spring or force estimate. Both the
        simulator and virtual reference receive it. Torso counter-wrenches and
        spring caps are bypassed so the requested physical load is unchanged.
        """
        if not math.isfinite(magnitude) or magnitude < 0.0:
            raise ValueError("Stable force magnitude must be finite and non-negative")
        direction_t = torch.as_tensor(direction, dtype=torch.float32, device=self.device)
        if direction_t.shape != (3,) or not torch.isfinite(direction_t).all():
            raise ValueError("Stable force direction must contain three finite numbers")
        norm = direction_t.norm()
        if norm < 1e-6:
            raise ValueError("Stable force direction must be nonzero")
        self.eval_stable_magnitude = float(magnitude)
        self.eval_stable_direction_w = direction_t / norm

    def _is_stable_replay(self):
        return self.eval_force_schedule is not None and self.eval_force_schedule["mode"] == "stable"

    def _stable_force_w(self):
        if self.eval_stable_magnitude is None or self.eval_stable_direction_w is None:
            raise RuntimeError("Stable replay requires magnitude and world direction")
        vector = self.eval_stable_direction_w * self.eval_stable_magnitude
        mask = self.eval_force_body_mask.reshape(1, -1, 1)
        return vector.reshape(1, 1, 3) * self.force_scale.unsqueeze(1) * mask

    def _constant_mask(self):
        if self._is_stable_replay():
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        random_schedule = self.eval_force_schedule is None or self.eval_force_schedule["mode"] == "random"
        if self.threshold_following and random_schedule:
            return self.load_is_constant
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _constant_load_w(self):
        if self._is_stable_replay():
            return self._stable_force_w()
        return self.constant_force_w * self.force_scale.unsqueeze(1) * self.force_enable

    def _physical_load_w(self, current_b):
        max_force = self.max_force if self.eval_max_force is None else self.eval_max_force
        spring_b = clamp_norm(self.force_kp * (self.force_origin_b - current_b), max_force)
        root_quat = self.asset.data.root_quat_w.unsqueeze(1)
        spring_w = quat_apply(root_quat, spring_b)
        load = torch.where(self._constant_mask()[:, None, None], self._constant_load_w(), spring_w)
        overlay = self._eval_carry_overlay_w()
        if overlay is not None:
            load = load + overlay
        if getattr(self, "carry_load_enabled", False) and not self._is_stable_replay():
            scale = self.force_scale.unsqueeze(1)
            vert_w = (
                self.vert_current_force_w
                if getattr(self, "carry_async_vertical", False)
                else self.carry_vertical_force_w * scale
            )
            load = load + vert_w + quat_apply(root_quat, self.carry_opposing_force_b * scale)
        if self.threshold_following and not self._is_stable_replay():
            # Limit the actual resultant, rather than hiding it with a torso
            # counter-force. Use the identical law in the virtual reference.
            if getattr(self, "anisotropic_admittance", False):
                # Limit horizontal and vertical resultants independently so heavy vertical
                # payloads never attenuate ongoing horizontal pulling forces.
                net_xy = load[..., :2].sum(dim=1).norm(dim=-1, keepdim=True)
                scale_xy = (self.net_force_limit / net_xy.clamp_min(1e-6)).clamp_max(1.0)
                net_z = load[..., 2].sum(dim=1).abs().unsqueeze(-1)
                scale_z = (self.net_vertical_force_limit / net_z.clamp_min(1e-6)).clamp_max(1.0)
                load = torch.cat(
                    (load[..., :2] * scale_xy.unsqueeze(-1), load[..., 2:3] * scale_z.unsqueeze(-1)),
                    dim=-1,
                )
            else:
                net_norm = load.sum(dim=1).norm(dim=-1, keepdim=True)
                scale = (self.net_force_limit / net_norm.clamp_min(1e-6)).clamp_max(1.0)
                load = load * scale.unsqueeze(-1)
        return load

    def _update_body_reference(self, physical_force_w):
        if self.threshold_following:
            # One threshold on the resultant horizontal load, not one safe
            # budget per link. Opposing two-hand forces do not command walking.
            total = physical_force_w.sum(dim=1).clone()
            total[:, 2] = 0.0
            self.follow_input_force_w[:] = total
            magnitude = total.norm(dim=-1, keepdim=True)
            excess = (magnitude - self.safe_force_limit).clamp_min(0.0)
            total = total * excess / magnitude.clamp_min(1e-6)
            total = clamp_norm(total, self.net_force_limit)
            self.follow_excess_force_w[:] = total
        else:
            total = clamp_norm(self.force_expected_w.sum(dim=1), self.net_force_limit)
            if self.following_rewards:
                total[:, 2] = 0.0
        acceleration = clamp_norm(
            (total - self.body_damping * self.root_vel_ref_w) / self.body_mass, self.body_acc_limit)
        self.root_vel_ref_w[:] = clamp_norm(
            self.root_vel_ref_w + acceleration * self.env.step_dt, self.body_vel_limit)
        self.root_pos_ref_w[:] = self.asset.data.root_pos_w + self.root_vel_ref_w * self.env.step_dt
        if getattr(self, "dual_spring_height", False):
            # Threshold-triggered vertical leg compliance:
            # F_down <= pelvis_drop_threshold -> stay upright (0 drop);
            # F_down > pelvis_drop_threshold -> pelvis drops linearly with excess / leg_stiffness,
            # and rises automatically when load is relieved.
            downward = (-physical_force_w.sum(dim=1)[:, 2:3]).clamp_min(0.0)
            excess_down = (downward - self.pelvis_drop_threshold).clamp_min(0.0)
            pelvis_drop = (excess_down / self.leg_stiffness).clamp(0.0, self.pelvis_max_drop)
            target_h = self.base_root_height_ref - pelvis_drop
            self.root_height_ref.lerp_(target_h, self.pelvis_height_alpha)
        self._update_heading_arbitration()

    def _current_forward_w(self):
        forward = torch.zeros_like(self.heading_ref_w)
        forward[:, 0] = 1.0
        return quat_apply(self.asset.data.root_quat_w, forward)

    def _update_heading_arbitration(self):
        current_fwd = self._current_forward_w()
        heading = torch.atan2(current_fwd[:, 1], current_fwd[:, 0])
        vel_xy = self.root_vel_ref_w[:, :2]
        speed = vel_xy.norm(dim=-1)
        translating = speed > self.moving_speed_threshold
        if getattr(self, "eval_rc_yaw_rate", None) is not None:
            rc_w = torch.full_like(heading, float(self.eval_rc_yaw_rate))
        elif hasattr(self, "rc_yaw_rate"):
            rc_w = self.rc_yaw_rate * self.force_scale[:, 0]
        else:
            return
        rc_active = rc_w.abs() > 0.05
        pull_yaw = torch.atan2(vel_xy[:, 1], vel_xy[:, 0])
        delta_raw = pull_yaw - heading
        delta_theta = torch.where(
            translating,
            torch.atan2(delta_raw.sin(), delta_raw.cos()),
            torch.zeros_like(heading),
        )
        if self.heading_mode == "follow_pull":
            enter_rad = math.radians(self.backward_enter_deg)
            exit_rad = math.radians(self.backward_exit_deg)
            prev_back = self.backward_mode
            prev_holding = (~self.rc_active) & (~self.turn_align_mode)
            back_mode = translating & (~rc_active) & (
                (delta_theta.abs() > enter_rad) | (prev_back & (delta_theta.abs() > exit_rad))
            )
            turn_align = translating & (~rc_active) & (~back_mode)
            auto_wz = (self.heading_turn_gain * delta_theta).clamp(
                -self.max_turn_yaw_rate, self.max_turn_yaw_rate
            )
            target_wz = torch.where(rc_active, rc_w, torch.where(turn_align, auto_wz, torch.zeros_like(rc_w)))
            refresh_hold = (~prev_holding) | rc_active | turn_align
            self.hold_heading_w[:] = torch.where(refresh_hold.unsqueeze(-1), current_fwd, self.hold_heading_w)
            self.backward_mode[:] = back_mode
            self.turn_align_mode[:] = turn_align
        else:
            target_wz = torch.where(rc_active, rc_w, torch.zeros_like(rc_w))
            self.hold_heading_w[:] = self.heading_ref_w
            self.backward_mode[:] = False
            self.turn_align_mode[:] = False

        self.rc_yaw_rate_active[:] = rc_w
        self.rc_active[:] = rc_active
        self.target_yaw_rate[:] = target_wz
        self.pull_angle_error[:] = delta_theta

    def effective_stepping_speed(self):
        target = self._reward_value("velocity", self.root_vel_ref_w)[:, :2]
        target_wz = self._reward_value("target_yaw_rate", self.target_yaw_rate)
        return target.norm(dim=-1) + self.turn_stepping_radius * target_wz.abs()

    def set_eval_spring(
        self,
        stiffness: float | None = None,
        offset: float | None = None,
        max_force: float | None = None,
        direction: list[float] | tuple[float, float, float] | None = None,
        safe_force: float | None = None,
        body_names: list[str] | tuple[str, ...] | None = None,
    ):
        """Override spring parameters for deterministic replay only."""
        if stiffness is not None and stiffness < 0.0:
            raise ValueError("Evaluation spring stiffness must be non-negative")
        if offset is not None and offset < 0.0:
            raise ValueError("Evaluation spring offset must be non-negative")
        if max_force is not None and max_force <= 0.0:
            raise ValueError("Evaluation max force must be positive")
        if safe_force is not None and not 5.0 <= safe_force <= 15.0:
            raise ValueError("Evaluation safe force must be between 5 and 15 N")
        if direction is not None:
            direction_t = torch.as_tensor(direction, dtype=torch.float32, device=self.device)
            if direction_t.numel() != 3 or direction_t.norm() < 1e-6:
                raise ValueError("Evaluation spring direction must be a nonzero 3-vector")
            self.eval_direction_b = direction_t / direction_t.norm()
        self.eval_spring_k = None if stiffness is None else float(stiffness)
        self.eval_spring_offset = None if offset is None else float(offset)
        self.eval_max_force = None if max_force is None else float(max_force)
        self.eval_safe_force = None if safe_force is None else float(safe_force)
        self.eval_force_body_mask[:] = False
        if body_names is None:
            self.eval_force_body_mask[:] = True
        else:
            requested = set(body_names)
            available = {
                self.asset.body_names[i] for i in self.force_apply_idx_asset.tolist()
            }
            unknown = requested - available
            if unknown or not requested:
                raise ValueError(
                    f"Unknown evaluation force bodies: {sorted(unknown)}; "
                    f"select at least one of: {sorted(available)}"
                )
            for force_i, asset_i in enumerate(self.force_apply_idx_asset.tolist()):
                self.eval_force_body_mask[force_i] = self.asset.body_names[asset_i] in requested

    def _update_eval_schedule(self):
        schedule = self.eval_force_schedule
        if schedule is None or schedule["mode"] == "random":
            self._update_schedule()
            return

        time_s = self.eval_force_step.float().unsqueeze(-1) * self.env.step_dt
        mode = schedule["mode"]
        if mode == "off":
            scale = torch.zeros_like(time_s)
        elif mode in {"spring", "on"}:
            scale = torch.ones_like(time_s)
        else:
            end_s = schedule["end_s"]
            if end_s is None and mode != "stable":
                raise ValueError("Pulse evaluation schedule requires end_s")
            active = time_s >= schedule["start_s"]
            if end_s is not None:
                active &= time_s < end_s
            scale = active.float()
            ramp_s = schedule["ramp_s"]
            if ramp_s > 0.0:
                ramp_in = ((time_s - schedule["start_s"]) / ramp_s).clamp(0.0, 1.0)
                if end_s is None:
                    scale = scale * ramp_in
                else:
                    ramp_out = ((end_s - time_s) / ramp_s).clamp(0.0, 1.0)
                    scale = scale * torch.minimum(ramp_in, ramp_out)

        self.force_scale[:] = scale
        self.force_enable[:] = scale.unsqueeze(1) > 0.0
        self.force_enable[:] &= self.eval_force_body_mask.reshape(1, -1, 1)
        if getattr(self, "eval_carry_vertical_n", 0.0) > 0.0 or getattr(self, "eval_carry_opposing_n", 0.0) > 0.0:
            self.force_enable[:, self.left_hand_force_idx, 0] = True
            self.force_enable[:, self.right_hand_force_idx, 0] = True
        self.force_kp = self.force_kp_nominal * self.force_enable * scale.unsqueeze(1)
        self.eval_force_step += 1

    def _update_schedule(self):
        if self.threshold_following:
            self._update_mixed_schedule()
            return
        self.force_timer -= 1
        active = self.force_enable.any(dim=(1, 2))
        begin_down = (self.force_timer <= 0) & active & (~self.force_ramping_down)
        idle_expired = (self.force_timer <= 0) & (~active) & (~self.force_ramping_down)
        if idle_expired.any():
            self._sample_force(idle_expired.nonzero(as_tuple=False).squeeze(-1))
        if begin_down.any():
            ids = begin_down.nonzero(as_tuple=False).squeeze(-1)
            self.force_ramping_down[ids] = True
            self.force_ramp_timer[ids] = torch.randint(
                self.ramp_time_range[0], self.ramp_time_range[1] + 1, (ids.numel(),),
                device=self.device, dtype=self.force_ramp_timer.dtype,
            )
            self.force_ramp_total[ids] = self.force_ramp_timer[ids]
        down = self.force_ramping_down
        if down.any():
            self.force_ramp_timer[down] -= 1
            self.force_scale[down] = (self.force_ramp_timer[down].float() / self.force_ramp_total[down].float().clamp_min(1)).unsqueeze(-1).clamp(0.0, 1.0)
            done = down & (self.force_ramp_timer <= 0)
            if done.any():
                ids = done.nonzero(as_tuple=False).squeeze(-1)
                self._sample_force(ids)
                self.force_ramping_down[ids] = False
        self.force_kp = self.force_kp_nominal * self.force_enable * self.force_scale.unsqueeze(-1)

    def _update_mixed_schedule(self):
        # A force event is ramp-in, hold, ramp-out, then resample. Idle events
        # retain their all-zero mask for the complete interval.
        self.load_age += 1
        total_steps = self.load_hold_steps + 2 * self.load_ramp_steps
        done = self.load_age >= total_steps
        if done.any():
            self._sample_force(done.nonzero(as_tuple=False).squeeze(-1))
        ramp = self.load_ramp_steps.float().clamp_min(1)
        ramp_in = self.load_age.float() / ramp
        ramp_out = (self.load_hold_steps + 2 * self.load_ramp_steps - self.load_age).float() / ramp
        self.force_scale[:] = torch.minimum(ramp_in, ramp_out).clamp(0, 1).unsqueeze(-1)
        spring_mask = self._horiz_force_enable if getattr(self, "carry_async_vertical", False) else self.force_enable
        self.force_kp = self.force_kp_nominal * spring_mask * self.force_scale.unsqueeze(1)
        self._update_async_vertical()

    def before_update(self):
        new_ids = None
        if (~self.nominal_initialized).any():
            ids = (~self.nominal_initialized).nonzero(as_tuple=False).squeeze(-1)
            new_ids = ids
            current = self._current_hand_b().detach()
            self.nominal_hand_b[ids] = current[ids]
            self.nominal_initialized[ids] = True
            self.force_origin_b[ids] = self.nominal_hand_b[ids] + self.force_dir_b[ids] * self.force_offset[ids]
            self.admit.reset(ids, self.nominal_hand_b[ids], torch.zeros_like(self.nominal_hand_b[ids]))

        if not self.compliance:
            self.force_enable.zero_()
            self.force_kp.zero_()
        else:
            self._update_eval_schedule()

        root_pos = self.asset.data.root_pos_w.unsqueeze(1)
        root_quat = self.asset.data.root_quat_w.unsqueeze(1)
        current_b = self._current_hand_b()
        force_limit = self.safe_force_limit.unsqueeze(1)
        drive_kp = force_limit / 0.05
        drive_kd = 2.0 * torch.sqrt(drive_kp * 0.1)
        aniso = getattr(self, "anisotropic_admittance", False)
        if aniso:
            kp_z = self.arm_z_stiffness
            kd_z = 2.0 * math.sqrt(kp_z * 0.1)
        physical_w = self._physical_load_w(current_b)
        for _ in range(4):
            err = self.nominal_hand_b - self.admit.x[0]
            vel = self.admit.v[0]
            if aniso:
                drive_xy = clamp_norm(drive_kp * err[..., :2] - drive_kd * vel[..., :2], force_limit)
                drive_z = (kp_z * err[..., 2:3] - kd_z * vel[..., 2:3]).clamp(-self.arm_z_force_limit, self.arm_z_force_limit)
                drive = torch.cat((drive_xy, drive_z), dim=-1)
            else:
                drive = drive_kp * err - drive_kd * vel
                drive = clamp_norm(drive, force_limit)
            ext = quat_apply_inverse(root_quat, self._physical_load_w(self.admit.x[0]))
            self.admit.step(drive, ext)
            self._bound_hand_reference()
        self.force_drive_b[:] = drive
        self.force_drive_w[:] = quat_apply(root_quat, drive)

        self.force_interact_b[:] = ext
        self.force_interact_w[:] = quat_apply(root_quat, ext)

        self.force_keypoint_b[:] = self.admit.x[0]
        self.force_keypoint_w[:] = quat_apply(root_quat, self.force_keypoint_b) + root_pos
        self.force_keypoint_vel_w[:] = (self.force_keypoint_w - self.force_keypoint_w_prev) / self.env.step_dt
        if new_ids is not None:
            self.force_keypoint_w_prev[new_ids] = self.force_keypoint_w[new_ids]
            self.force_keypoint_vel_w[new_ids] = 0.0
        self.force_keypoint_w_prev[:] = self.force_keypoint_w
        expected_w = self._physical_load_w(self.force_keypoint_b)
        expected_b = quat_apply_inverse(root_quat, expected_w)
        self.force_expected_b[:] = expected_b
        self.force_expected_w[:] = expected_w

        # Body-level admittance: the reference is explicitly bounded and is
        # independent from the hand admittance mass used above.
        self._update_body_reference(physical_w)

        self._cum_error[:, 0] = (self.asset.data.root_pos_w[:, 2] - self.root_height_ref[:, 0]).abs()
        self._cum_error[:, 1] = self.asset.data.projected_gravity_b[:, :2].norm(dim=-1)
        self._cum_error[:, 2] = (self.force_keypoint_w - self.asset.data.body_pos_w[:, self.force_apply_idx_asset]).norm(dim=-1).mean(dim=-1)

    def update(self):
        if self.following_rewards:
            self._accumulate_tracking_metrics()

    def _bound_hand_reference(self):
        if self.hand_reference_limit is None:
            return
        delta = self.admit.x[0] - self.nominal_hand_b
        distance = delta.norm(dim=-1, keepdim=True)
        direction = delta / distance.clamp_min(1e-6)
        outside = distance > self.hand_reference_limit
        self.admit.x[0] = self.nominal_hand_b + clamp_norm(delta, self.hand_reference_limit)
        # Anti-windup: discard only outward velocity at the displacement bound.
        outward = (self.admit.v[0] * direction).sum(-1, keepdim=True).clamp_min(0.0)
        self.admit.v[0] -= outside * outward * direction

    def _moving(self):
        target = self._reward_value("velocity", self.root_vel_ref_w)
        return target[:, :2].norm(dim=-1, keepdim=True) > self.moving_speed_threshold

    def _reward_value(self, name, current):
        # BaseEnv prepares the NEXT command before computing this interval's
        # reward. Compare physical outcomes with the command actually executed.
        if not self.threshold_following or name not in self._reward_reference:
            return current
        valid = self._reward_reference_valid.reshape((-1,) + (1,) * (current.ndim - 1))
        return torch.where(valid, self._reward_reference[name], current)

    def _active_force_mean(self, values):
        mask = self._reward_value("enabled", self.force_enable).squeeze(-1).to(values.dtype)
        return (values * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1.0)

    def point_velocity_w(self):
        # Isaac body_lin_vel_w is a COM velocity, while body_pos_w is a link
        # origin. Never compare those different points in the new task.
        if getattr(self, "link_velocity_tracking", False):
            return self.asset.data.body_link_lin_vel_w
        return self.asset.data.body_lin_vel_w

    def root_velocity_w(self):
        if getattr(self, "link_velocity_tracking", False):
            return self.asset.data.root_link_lin_vel_w
        return self.asset.data.root_lin_vel_w

    def _focused_state(self):
        target = self._reward_value("hand_position_b", self.force_keypoint_b)
        nominal = self._reward_value("nominal_b", self.nominal_hand_b)
        desired = target - nominal
        actual = self._current_hand_b() - nominal
        # Keep a recovering point active after the external load is removed.
        mask = self._reward_value("enabled", self.force_enable).squeeze(-1)
        mask = mask | (desired.norm(dim=-1) > 0.005)
        return actual, desired, mask

    def _masked_point_mean(self, values, mask):
        weights = mask.to(values.dtype)
        return (values * weights).sum(-1, keepdim=True) / weights.sum(-1, keepdim=True).clamp_min(1)

    def active_point_position(self):
        actual, desired, mask = self._focused_state()
        errors = (actual - desired).norm(dim=-1)
        score = self._masked_point_mean(torch.exp(-errors / self.active_position_sigma), mask)
        return score, mask.any(-1, keepdim=True) & self.focused_tracking

    def active_point_velocity(self):
        _, _, mask = self._focused_state()
        target = self._reward_value("hand_velocity", self.force_keypoint_vel_w)
        errors = (self.point_velocity_w()[:, self.force_apply_idx_asset] - target).norm(dim=-1)
        score = self._masked_point_mean(torch.exp(-errors / self.active_velocity_sigma), mask)
        return score, mask.any(-1, keepdim=True) & self.focused_tracking

    def active_point_displacement_error(self):
        actual, desired, mask = self._focused_state()
        # Relative error: freezing costs 0.5, reverse yielding costs more.
        # The floor handles weak loads/release without division by zero.
        scale = desired.norm(dim=-1).clamp_min(self.displacement_scale_floor)
        error = (actual - desired).norm(dim=-1) / scale
        huber = torch.where(error < 1, 0.5 * error.square(), error - 0.5).clamp_max(4)
        return -self._masked_point_mean(huber, mask), mask.any(-1, keepdim=True) & self.focused_tracking

    def _accumulate_focused_metrics(self):
        actual, desired, active = self._focused_state()
        load = self._reward_value("input", self.follow_input_force_w).norm(dim=-1)
        safe = self._reward_value("safe", self.safe_force_limit).squeeze(-1)
        below = active & ((load > 0.1) & (load <= safe))[:, None]
        errors = (actual - desired).norm(dim=-1)
        velocity = self.point_velocity_w()[:, self.force_apply_idx_asset]
        v_error = (velocity - self._reward_value("hand_velocity", self.force_keypoint_vel_w)).norm(dim=-1)
        directional = below & (desired.norm(dim=-1) >= 0.005)
        gain = (actual * desired).sum(-1) / desired.square().sum(-1).clamp_min(1e-6)
        self.focused_metric_sums += torch.stack([
            (errors * below).sum(), (v_error * below).sum(), below.sum(),
            (gain.clamp(-4, 4) * directional).sum(), ((gain < 0) & directional).sum(), directional.sum(),
            (errors * active).sum(), active.sum()])

    def _heading_error(self):
        current = self._current_forward_w()[:, :2]
        reference = self.hold_heading_w[:, :2] if self.heading_mode == "follow_pull" else self.heading_ref_w[:, :2]
        cross = current[:, 0] * reference[:, 1] - current[:, 1] * reference[:, 0]
        dot = (current * reference).sum(-1)
        return torch.atan2(cross, dot).unsqueeze(-1)

    def _accumulate_tracking_metrics(self):
        moving = self._moving().squeeze(-1)
        speed = self.root_velocity_w()[:, :2]
        target = self._reward_value("velocity", self.root_vel_ref_w)[:, :2]
        target_speed = target.norm(dim=-1)
        error = (speed - target).norm(dim=-1)
        progress = (speed * target).sum(-1) / target_speed.square().clamp_min(1e-6)
        active = self._reward_value("enabled", self.force_enable).squeeze(-1)
        expected = self._reward_value("expected", self.force_expected_w)
        hand_target = self._reward_value("hand_position", self.force_keypoint_w)
        force_error = (self.force_applied_w-expected).norm(dim=-1)
        hand_error = (self.asset.data.body_pos_w[:, self.force_apply_idx_asset]-hand_target).norm(dim=-1)
        contact = self.contact_sensor.data.current_contact_time[:, self.foot_sensor_ids] > 0
        foot_speed = self.point_velocity_w()[:, self.foot_asset_ids, :2].norm(dim=-1)
        tracked = moving & (error < self.tracking_tolerance) & (progress >= 0.8)
        values = [
            moving.sum(), (~moving).sum(), (error * moving).sum(),
            (speed.norm(dim=-1) * moving).sum(), (target_speed * moving).sum(),
            (progress * moving).sum(), tracked.sum(),
            (speed.norm(dim=-1) * (~moving)).sum(),
            self.asset.data.root_ang_vel_w[:, 2].abs().sum(),
            self._heading_error().abs().sum(), (force_error * active).sum(),
            active.sum(), (hand_error * active).sum(), (foot_speed * contact).sum(),
            contact.sum(), (contact.sum(-1) == 1).sum(),
        ]
        self.metric_sums += torch.stack(values)
        if getattr(self, "focused_tracking", False):
            self._accumulate_focused_metrics()
        if self.threshold_following:
            norm = self._reward_value("input", self.follow_input_force_w).norm(dim=-1)
            excess = self._reward_value("excess", self.follow_excess_force_w).norm(dim=-1)
            bound = (self.force_keypoint_b - self.nominal_hand_b).norm(dim=-1)
            at_bound = (bound >= self.hand_reference_limit - 1e-5).float().mean(-1) if self.hand_reference_limit else torch.zeros_like(norm)
            self.threshold_metric_sums += torch.stack([
                self._reward_value("constant", self._constant_mask()).float().sum(),
                (norm > self._reward_value("safe", self.safe_force_limit)[:, 0]).float().sum(),
                norm.sum(), excess.sum(), at_bound.sum(), torch.ones_like(norm).sum()])
        if getattr(self, "carry_pose_enabled", False) or getattr(self, "dual_spring_height", False) or getattr(self, "carry_load_enabled", False):
            target_h = self._reward_value("root_height", self.root_height_ref)[:, 0]
            actual_h = self.asset.data.root_pos_w[:, 2]
            drop = (self.base_root_height_ref[:, 0] - target_h).clamp_min(0.0)
            actual_drop = self.base_root_height_ref[:, 0] - actual_h
            drop_err = (actual_h - target_h).abs()
            vload = (-self.force_applied_w.sum(dim=1)[:, 2]).clamp_min(0.0)
            opp = self.carry_opposing_force_b.abs().sum(dim=(1, 2)) * 0.5 * self.force_scale[:, 0]
            self.carry_metric_sums += torch.stack([
                drop.sum(), actual_drop.sum(), drop_err.sum(),
                vload.sum(), opp.sum(), self.carry_pose_active.float().sum(),
            ])

    def tracking_diagnostics(self):
        """Conditional physical metrics since the last training log call."""
        if not self.following_rewards:
            return {}
        s = self.metric_sums
        count = (s[0] + s[1]).clamp_min(1)
        moving_count = s[0].clamp_min(1)
        rest_count = s[1].clamp_min(1)
        active_count = s[11].clamp_min(1)
        names = ["moving_fraction", "moving_velocity_error_m_s", "moving_actual_speed_m_s",
                 "moving_target_speed_m_s", "moving_progress_ratio", "moving_tracking_fraction",
                 "rest_speed_m_s", "yaw_rate_abs_rad_s", "heading_error_abs_rad",
                 "active_force_error_N", "active_hand_error_m", "contact_slip_speed_m_s",
                 "single_support_fraction", "moving_samples", "rest_samples", "active_force_samples"]
        values = torch.stack([
            s[0]/count, s[2]/moving_count, s[3]/moving_count, s[4]/moving_count,
            s[5]/moving_count, s[6]/moving_count, s[7]/rest_count, s[8]/count,
            s[9]/count, s[10]/active_count, s[12]/active_count,
            s[13]/s[14].clamp_min(1), s[15]/count, s[0], s[1], s[11],
        ]).detach().cpu().tolist()
        self.metric_sums.zero_()
        result = {f"settle/{name}": value for name, value in zip(names, values)}
        if getattr(self, "focused_tracking", False):
            f = self.focused_metric_sums
            names = ["below_safe_point_error_m", "below_safe_point_velocity_error_m_s",
                     "below_safe_displacement_gain", "below_safe_reverse_fraction",
                     "focused_point_error_m", "below_safe_point_samples", "below_safe_direction_samples"]
            values = torch.stack([f[0]/f[2].clamp_min(1), f[1]/f[2].clamp_min(1),
                                  f[3]/f[5].clamp_min(1), f[4]/f[5].clamp_min(1),
                                  f[6]/f[7].clamp_min(1), f[2], f[5]]).detach().cpu().tolist()
            result.update({f"settle/{k}": v for k, v in zip(names, values)})
            f.zero_()
        if self.threshold_following:
            stats = self.threshold_metric_sums
            extra_names = ["constant_load_fraction", "over_safe_fraction", "known_planar_load_N",
                           "follow_excess_N", "hand_reference_bound_fraction"]
            extra_values = (stats[:5] / stats[5].clamp_min(1)).detach().cpu().tolist()
            result.update({f"settle/{name}": value for name, value in zip(extra_names, extra_values)})
            result["settle/load_curriculum_scale"] = self.load_curriculum_scale
            stats.zero_()
        if getattr(self, "carry_pose_enabled", False) or getattr(self, "dual_spring_height", False) or getattr(self, "carry_load_enabled", False):
            cs = self.carry_metric_sums
            cvals = (cs / count).detach().cpu().tolist()
            result.update({
                "settle/carry_pelvis_drop_m": cvals[0],
                "settle/carry_actual_pelvis_drop_m": cvals[1],
                "settle/carry_pelvis_drop_error_m": cvals[2],
                "settle/carry_vertical_load_N": cvals[3],
                "settle/carry_opposing_load_N": cvals[4],
                "settle/carry_pose_fraction": cvals[5],
            })
            cs.zero_()
        return result

    def step(self, substep: int):
        if substep == 0:
            self.force_apply_buffer.zero_()
            self.torque_apply_buffer.zero_()
            if self.threshold_following:
                self._reward_reference = {name: value.clone() for name, value in dict(
                    velocity=self.root_vel_ref_w, expected=self.force_expected_w,
                    hand_position=self.force_keypoint_w, hand_velocity=self.force_keypoint_vel_w,
                    hand_position_b=self.force_keypoint_b, nominal_b=self.nominal_hand_b,
                    enabled=self.force_enable, constant=self._constant_mask(), safe=self.safe_force_limit,
                    input=self.follow_input_force_w, excess=self.follow_excess_force_w,
                    root_height=self.root_height_ref,
                    target_yaw_rate=self.target_yaw_rate, pull_angle_error=self.pull_angle_error,
                    rc_active=self.rc_active, turn_align_mode=self.turn_align_mode).items()}
                self._reward_reference_valid[:] = True
        if not self.compliance:
            return
        root_quat = self.asset.data.root_quat_w.unsqueeze(1)
        if self._is_stable_replay():
            self.force_applied_w[:] = self._stable_force_w()
            overlay = self._eval_carry_overlay_w()
            if overlay is not None:
                self.force_applied_w += overlay
            self.force_applied_b[:] = quat_apply_inverse(root_quat, self.force_applied_w)
            self.force_apply_buffer[:, self.force_apply_idx_asset] = self.force_applied_w
            # Keep the requested load exact. It acts at each selected rigid
            # body's center of mass; off-center forces naturally induce torque.
            self.asset.has_external_wrench = False
            return
        hand_pos = self.asset.data.body_pos_w[:, self.force_apply_idx_asset]
        current_b = quat_apply_inverse(root_quat, hand_pos - self.asset.data.root_pos_w.unsqueeze(1))
        self.force_applied_w[:] = self._physical_load_w(current_b)
        self.force_applied_b[:] = quat_apply_inverse(root_quat, self.force_applied_w)
        self.force_apply_buffer[:, self.force_apply_idx_asset] = self.force_applied_w
        hand_quat = self.asset.data.body_quat_w[:, self.force_apply_idx_asset]
        delta_w = quat_apply(hand_quat, self.force_pos_delta)
        self.torque_apply_buffer[:, self.force_apply_idx_asset] = torch.cross(delta_w, self.force_applied_w, dim=-1)
        if self.threshold_following:
            # Train on the same uncompensated physical wrench used by stable
            # replay. A torso counter-wrench would conceal single-hand torque.
            constant = self._constant_mask()[:, None, None]
            self.torque_apply_buffer[:, self.force_apply_idx_asset] *= ~constant
            self.asset.has_external_wrench = False
        else:
            self._limit_net_wrench()

    def _limit_net_wrench(self):
        pos = self.asset.data.body_pos_w[:, self.force_apply_idx_asset]
        torso = self.asset.data.body_pos_w[:, self.torso_idx_asset].unsqueeze(1)
        f = self.force_apply_buffer[:, self.force_apply_idx_asset]
        tau = self.torque_apply_buffer[:, self.force_apply_idx_asset]
        net_f = f.sum(1)
        net_tau = torch.cross(pos - torso, f, dim=-1).sum(1) + tau.sum(1)
        f_allowed = net_f * torch.clamp(self.net_force_limit / net_f.norm(dim=-1, keepdim=True).clamp_min(1e-8), max=1.0)
        tau_allowed = net_tau * torch.clamp(self.net_torque_limit / net_tau.norm(dim=-1, keepdim=True).clamp_min(1e-8), max=1.0)
        self.force_apply_buffer[:, self.torso_idx_asset] = f_allowed - net_f
        self.torque_apply_buffer[:, self.torso_idx_asset] = tau_allowed - net_tau
        self.asset.has_external_wrench = False


    def command(self):
        if self.threshold_following:
            # Both actors consume this group. Unknown-load-derived targets
            # belong only in priv; adapt cannot remove ordinary actor inputs.
            return self.safe_force_limit
        keypoint_b = self.force_keypoint_b.reshape(self.num_envs, -1)
        return torch.cat([keypoint_b, self.safe_force_limit], dim=-1)


    def yield_command(self):
        """Known task command, not a sensorless force estimate."""
        velocity_b = quat_apply_inverse(self.asset.data.root_quat_w, self.root_vel_ref_w)
        if self.heading_mode == "follow_pull":
            heading = (self.target_yaw_rate / max(self.heading_turn_gain, 1e-3)).clamp(-1.0, 1.0).unsqueeze(-1)
        else:
            heading = self._heading_error()
        return torch.cat([velocity_b, torch.cos(heading), torch.sin(heading)], dim=-1)


    def heading_command(self):
        # In "fixed" mode: relative to episode initial heading.
        # In "follow_pull" mode: carries ONLY the operator RC yaw command (0 when centered -> [1, 0]),
        # so real-robot/sim2sim student deployment needs zero F/T sensors and has zero compass drift.
        if getattr(self, "heading_mode", "fixed") == "follow_pull":
            heading = (self.rc_yaw_rate_active / max(self.heading_turn_gain, 1e-3)).clamp(-1.0, 1.0).unsqueeze(-1)
        else:
            heading = self._heading_error()
        return torch.cat([torch.cos(heading), torch.sin(heading)], dim=-1)


    def force_priv(self):
        if self.threshold_following:
            root_quat = self.asset.data.root_quat_w
            return torch.cat([
                self.force_keypoint_b.reshape(self.num_envs, -1),
                self.admit.v[0].reshape(self.num_envs, -1),
                self.force_applied_b.reshape(self.num_envs, -1),
                self.force_expected_b.reshape(self.num_envs, -1),
                quat_apply_inverse(root_quat, self.root_vel_ref_w),
                quat_apply_inverse(root_quat, self.follow_input_force_w),
                quat_apply_inverse(root_quat, self.follow_excess_force_w),
            ], dim=-1)
        return torch.cat([
            self.force_keypoint_b.reshape(self.num_envs, -1),
            self.force_applied_b.reshape(self.num_envs, -1),
            self.force_expected_b.reshape(self.num_envs, -1),
            self.root_vel_ref_w,
            self.force_timer.float().unsqueeze(-1),
        ], dim=-1)


    def target_joint_pos_obs(self):
        if hasattr(self, "target_joint_pos"):
            return self.target_joint_pos
        return self.init_joint_pos.expand(self.num_envs, -1)


    def target_projected_gravity_b(self):
        return torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)


    def force_target_tracking(self):
        target = self._reward_value("hand_position", self.force_keypoint_w)
        error = (self.asset.data.body_pos_w[:, self.force_apply_idx_asset] - target).norm(dim=-1).mean(dim=-1, keepdim=True)
        return _exp_error(error, 0.08)

    def force_target_vel_tracking(self):
        target = self._reward_value("hand_velocity", self.force_keypoint_vel_w)
        error = (self.point_velocity_w()[:, self.force_apply_idx_asset] - target).norm(dim=-1).mean(dim=-1, keepdim=True)
        return _exp_error(error, 0.5)

    def force_reward(self):
        errors = (self.force_applied_w - self._reward_value("expected", self.force_expected_w)).norm(dim=-1)
        if self.following_rewards:
            error = self._active_force_mean(errors)
            valid = self._reward_value("enabled", self.force_enable).any(dim=1)
            if self.threshold_following:
                valid = valid & ~self._reward_value("constant", self._constant_mask()).unsqueeze(-1)
            return _exp_error(error, 4.0), valid
        error = errors.mean(dim=-1, keepdim=True)
        return _exp_error(error, 8.0)

    def force_exd_penalty(self):
        if getattr(self, "anisotropic_admittance", False):
            force_norm = self.force_applied_w[..., :2].norm(dim=-1)
        else:
            force_norm = self.force_applied_w.norm(dim=-1)
        excess = (force_norm - self._reward_value("safe", self.safe_force_limit)).clamp_min(0.0)
        if self.following_rewards:
            valid = self._reward_value("enabled", self.force_enable).any(dim=1)
            if self.threshold_following:
                valid = valid & ~self._reward_value("constant", self._constant_mask()).unsqueeze(-1)
            return -self._active_force_mean(excess) / 10.0, valid
        return -excess.mean(dim=-1, keepdim=True) / 10.0

    def stand_height(self):
        target_h = self._reward_value("root_height", self.root_height_ref)
        error = (self.asset.data.root_pos_w[:, 2:3] - target_h).abs()
        return _exp_error(error, self.stand_height_sigma)

    def stand_upright(self):
        error = self.asset.data.projected_gravity_b[:, :2].norm(dim=-1, keepdim=True)
        return _exp_error(error, 0.25)

    def stand_lower_body(self):
        if self.lower_joint_ids.numel() == 0:
            return torch.ones(self.num_envs, 1, device=self.device)
        error = (self.asset.data.joint_pos[:, self.lower_joint_ids] - self.init_joint_pos[:, self.lower_joint_ids]).abs().mean(dim=-1, keepdim=True)
        score = _exp_error(error, 0.35)
        # Keep nominal posture as an idle objective; let the legs articulate
        # while a nonzero translation command is being tracked.
        return score * (1.0 - 0.9 * self._moving().float()) if self.following_rewards else score

    def body_yield_velocity(self):
        speed = self.root_velocity_w()[:, :2]
        target = self._reward_value("velocity", self.root_vel_ref_w)[:, :2]
        error = (speed - target).norm(dim=-1, keepdim=True)
        if self.following_rewards:
            score = torch.exp(-(error / self.tracking_sigma).square())
            if self.threshold_following:
                score *= self._balance_factor()
            return score, self._moving()
        force = self.force_expected_w.sum(dim=1)
        force_xy = force[:, :2]
        force_active = (force_xy.norm(dim=-1, keepdim=True) > 1.0).float()
        return force_active * _exp_error(error, 0.35) + (1.0 - force_active) * _exp_error(speed.norm(dim=-1, keepdim=True), 0.20)

    def body_rest_velocity(self):
        speed = self.root_velocity_w()[:, :2].norm(dim=-1, keepdim=True)
        target_wz = self._reward_value("target_yaw_rate", self.target_yaw_rate).unsqueeze(-1)
        sigma = torch.where(target_wz.abs() > 0.15, 0.10, 0.08)
        return torch.exp(-(speed / sigma).square()), ~self._moving()

    def _balance_factor(self):
        target_h = self._reward_value("root_height", self.root_height_ref)
        height_error = (self.asset.data.root_pos_w[:, 2:3] - target_h).abs()
        tilt = self.asset.data.projected_gravity_b[:, :2].norm(dim=-1, keepdim=True)
        return torch.exp(-(height_error / 0.10).square() - (tilt / 0.35).square())

    def body_velocity_error(self):
        # A dense Huber cost still distinguishes progress when the exponential
        # tracking score is near zero. Applies during braking and at rest too.
        target = self._reward_value("velocity", self.root_vel_ref_w)[:, :2]
        error = (self.root_velocity_w()[:, :2] - target).norm(dim=-1, keepdim=True) / 0.20
        return -torch.where(error < 1.0, 0.5 * error.square(), error - 0.5)

    def body_yield_stall(self):
        target = self._reward_value("velocity", self.root_vel_ref_w)[:, :2]
        progress = (self.root_velocity_w()[:, :2] * target).sum(-1, keepdim=True)
        progress = progress / target.square().sum(-1, keepdim=True).clamp_min(1e-6)
        # Zero speed costs one; reverse motion costs up to two. Overspeed is
        # handled by the vector tracking score rather than rewarded here.
        return -(1.0 - progress).clamp(0.0, 2.0), self._moving()

    def body_heading_tracking(self):
        if self.heading_mode == "fixed":
            return torch.exp(-(self._heading_error() / 0.25).square())
        target_wz = self._reward_value("target_yaw_rate", self.target_yaw_rate).unsqueeze(-1)
        pull_err = self._reward_value("pull_angle_error", self.pull_angle_error).unsqueeze(-1)
        rc_act = self._reward_value("rc_active", self.rc_active).unsqueeze(-1)
        turn_align = self._reward_value("turn_align_mode", self.turn_align_mode).unsqueeze(-1)
        holding = (~rc_act) & (~turn_align)
        wz_err = self.asset.data.root_ang_vel_w[:, 2:3] - target_wz
        rate_score = torch.exp(-(wz_err / 0.30).square())
        align_score = torch.exp(-(pull_err / 0.35).square())
        hold_score = torch.exp(-(self._heading_error() / 0.25).square())
        orient_score = torch.where(rc_act, torch.ones_like(rate_score), torch.where(turn_align, align_score, hold_score))
        return 0.65 * rate_score + 0.35 * orient_score

    def body_yaw_rate(self):
        target_wz = self._reward_value("target_yaw_rate", self.target_yaw_rate).unsqueeze(-1) if self.heading_mode == "follow_pull" else 0.0
        return -(self.asset.data.root_ang_vel_w[:, 2:3] - target_wz).square().clamp_max(9.0)

    def yield_step_air_time(self):
        touchdown = self.contact_sensor.compute_first_contact(self.env.step_dt)[:, self.foot_sensor_ids]
        air_time = self.contact_sensor.data.last_air_time[:, self.foot_sensor_ids]
        target = self._reward_value("velocity", self.root_vel_ref_w)[:, :2]
        translating = target.norm(dim=-1, keepdim=True) > self.moving_speed_threshold
        progress = (self.root_velocity_w()[:, :2] * target).sum(-1, keepdim=True)
        progress = progress / target.square().sum(-1, keepdim=True).clamp_min(1e-6)
        target_wz = self._reward_value("target_yaw_rate", self.target_yaw_rate).unsqueeze(-1)
        yaw_progress = (self.asset.data.root_ang_vel_w[:, 2:3] * target_wz) / target_wz.square().clamp_min(0.15**2)
        active_progress = torch.where(translating, progress, yaw_progress).clamp(0.0, 1.0)
        stepping = self.effective_stepping_speed().unsqueeze(-1) > self.moving_speed_threshold
        score = ((air_time - 0.12).clamp(0.0, 0.25) * touchdown).sum(-1, keepdim=True)
        score = score * active_progress
        if self.threshold_following:
            score *= self._balance_factor()
        return score, stepping
