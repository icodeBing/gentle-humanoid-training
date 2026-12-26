"""mjlab command/action terms; dynamics run at 200 Hz, control at 50 Hz."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import yaml
from pathlib import Path

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .compat import ContactBridge, EntityBridge, quat_apply
from .standing import StandingImpedanceCommand

SOURCE_CONFIG = Path(__file__).resolve().parents[1] / "cfg/task/G1/G1_settle.yaml"
CARRY_CONFIG = Path(__file__).resolve().parents[1] / "cfg/task/G1/G1_carry.yaml"
TASK_CONFIGS = {"settle": SOURCE_CONFIG, "carry": CARRY_CONFIG}


def task_config_path(task_name: str = "settle") -> Path:
    if task_name not in TASK_CONFIGS:
        raise ValueError(f"Unknown task_name {task_name!r}; expected one of {sorted(TASK_CONFIGS)}")
    return TASK_CONFIGS[task_name]


@dataclass(kw_only=True)
class SettleCommandCfg(CommandTermCfg):
    task_name: str = "settle"
    student_train: bool = False
    torso_replay: bool = False
    curriculum_steps: int = 500_000
    legacy_heading: bool = False

    def build(self, env):
        return SettleCommand(self, env)


class SettleCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        entity = env.scene["robot"]
        feet, names = entity.find_bodies(".*ankle_roll_link")
        contact = ContactBridge(env.scene["feet_ground_contact"], names)
        bridge = SimpleNamespace(
            num_envs=env.num_envs, device=env.device, physics_dt=env.physics_dt,
            step_dt=env.step_dt, decimation=env.cfg.decimation,
            scene={"robot": EntityBridge(entity), "contact_forces": contact,
                   "feet_ground_contact": contact},
        )
        params = yaml.safe_load(task_config_path(cfg.task_name).read_text())["command"]
        params.pop("_target_")
        if cfg.legacy_heading:
            params.update(heading_mode="fixed", pure_axis_probability=0.0)
        params["student_train"] = cfg.student_train
        params["body_patterns"] = [".*shoulder_yaw_link", ".*wrist_roll_link", ".*wrist_yaw_link"]
        if cfg.torso_replay:
            # Stable student replay only. Keep six sites and both hand indices
            # available without changing the training distribution or physics.
            params["body_patterns"] = ["torso_link$", "right_shoulder_yaw_link$",
                                       ".*wrist_roll_link", ".*wrist_yaw_link"]
        self.task = StandingImpedanceCommand(bridge, **params)
        self.task.foot_asset_ids = feet
        self.pending = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        from .observations import Proprioception
        self.proprio = Proprioception(env)

    @property
    def command(self):
        return self.task.command()

    def _resample_command(self, env_ids):
        # Event sampling is owned by the task, not the command-manager timer.
        pass

    def reset(self, env_ids):
        c = self.task
        super().reset(env_ids)
        self.pending[env_ids] = True
        c.nominal_initialized[env_ids] = False
        c._reward_reference_valid[env_ids] = False
        for value in (c.root_vel_ref_w, c.follow_input_force_w, c.follow_excess_force_w,
                      c.force_applied_w, c.force_applied_b, c._cum_error, c.eval_force_step,
                      c.rc_yaw_rate, c.rc_yaw_rate_active, c.target_yaw_rate, c.pull_angle_error,
                      c.carry_vertical_force_w, c.carry_opposing_force_b,
                      c.vert_age, c.vert_start_force_w, c.vert_target_force_w, c.vert_current_force_w):
            value[env_ids] = 0
        c.rc_active[env_ids] = False
        c.backward_mode[env_ids] = False
        c.turn_align_mode[env_ids] = False
        if getattr(c, "carry_pose_enabled", False) and len(env_ids):
            c.sample_target_pose(env_ids)
            entity = self._env.scene["robot"]
            pos = c.target_joint_pos[env_ids].clone()
            vel = torch.zeros_like(pos)
            entity.write_joint_state_to_sim(pos, vel, env_ids=env_ids)
            if hasattr(self._env, "sim") and hasattr(self._env.sim, "forward"):
                self._env.sim.forward()
            if hasattr(self._env, "action_manager"):
                action = self._env.action_manager.get_term("joint_pos")
                if hasattr(action, "last_substep_position"):
                    action.last_substep_position[env_ids] = pos
        return {}

    def _initialize(self, ids):
        """Called after mj_forward, never reading kinematics during reset writes."""
        c = self.task
        c.root_pos_ref_w[ids] = c.asset.data.root_pos_w[ids]
        c.root_height_ref[ids] = c.asset.data.root_pos_w[ids, 2:3]
        c.base_root_height_ref[ids] = c.root_height_ref[ids]
        forward = torch.zeros(len(ids), 3, device=self.device)
        forward[:, 0] = 1.0
        c.heading_ref_w[ids] = quat_apply(c.asset.data.root_quat_w[ids], forward)
        c.hold_heading_w[ids] = c.heading_ref_w[ids]
        c.force_reset(ids)
        c.force_kp[ids] = 0
        c.force_expected_w[ids] = 0
        c.force_expected_b[ids] = 0
        current = c._current_hand_b()[ids]
        c.nominal_hand_b[ids] = current
        c.force_origin_b[ids] = current + c.force_dir_b[ids] * c.force_offset[ids]
        c.admit.reset(ids, current)
        c.nominal_initialized[ids] = True
        c.force_keypoint_b[ids] = current
        position = c.asset.data.body_pos_w[ids][:, c.force_apply_idx_asset]
        c.force_keypoint_w[ids] = position
        c.force_keypoint_w_prev[ids] = position
        c.force_keypoint_vel_w[ids] = 0
        self.pending[ids] = False

    def compute(self, dt, env_ids=None):
        c = self.task
        initialized = self.pending.nonzero().flatten()
        if self.pending.any():
            self._initialize(initialized)
        self.proprio.update(env_ids=env_ids, reset_ids=initialized)
        if env_ids is not None or (isinstance(dt, (int, float)) and dt == 0):
            # An explicit/partial reset must not advance any load timeline.
            return
        self._update_metrics()
        c.step_schedule(self._env.common_step_counter / max(self.cfg.curriculum_steps, 1))
        # Prepare the NEXT reference before returning observations, as the
        # Isaac task does. The actor sees the same target that will be used
        # by the next physics interval. Never advance newly reset timelines.
        reset_ids = (dt == 0).nonzero().flatten() if isinstance(dt, torch.Tensor) else None
        saved = {}
        if reset_ids is not None and len(reset_ids):
            immutable = {"metric_sums", "threshold_metric_sums", "focused_metric_sums", "carry_metric_sums",
                         "force_apply_idx_asset", "lower_joint_ids", "eval_force_body_mask", "_carry_arm_joint_ids"}
            saved = {k: v[reset_ids].clone() for k, v in vars(c).items()
                     if k not in immutable and isinstance(v, torch.Tensor)
                     and v.ndim > 0 and v.shape[0] == self.num_envs}
            admit_x, admit_v = c.admit.x[:, reset_ids].clone(), c.admit.v[:, reset_ids].clone()
        c.before_update()
        if reset_ids is not None and len(reset_ids):
            for name, value in saved.items():
                getattr(c, name)[reset_ids] = value
            c.admit.x[:, reset_ids], c.admit.v[:, reset_ids] = admit_x, admit_v

    def _update_command(self, env_ids):
        pass

    def _update_metrics(self):
        # Called before preparing the next reference: compare the executed interval.
        self.task.update()


@dataclass(kw_only=True)
class SettleActionCfg(JointPositionActionCfg):
    max_delay: int = 4
    joint_offset_range: tuple[float, float] = (-.01, .01)

    def build(self, env):
        return SettleAction(self, env)


class SettleAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.substep = 0
        self.buffer = torch.zeros(self.num_envs, 3, self.action_dim, device=self.device)
        self.applied = torch.zeros_like(self._raw_actions)
        self.delay = torch.zeros(self.num_envs, 1, dtype=torch.long, device=self.device)
        self.boot_delay = torch.zeros_like(self.delay)
        self.alpha = torch.full((self.num_envs, 1), .9, device=self.device)
        self.base_offset = self._offset.clone()
        self.last_substep_velocity = torch.zeros_like(self._entity.data.joint_vel)
        self.last_substep_position = self._entity.data.joint_pos.clone()

    def process_actions(self, actions):
        self._raw_actions[:] = actions.clamp(-10, 10)
        self.buffer = self.buffer.roll(1, dims=1)
        self.buffer[:, 0] = self._raw_actions
        self.alpha.add_(torch.empty_like(self.alpha).uniform_(-.025, .025)).clamp_(.8, 1.)
        self.substep = 0

    def apply_actions(self):
        c = self._env.command_manager.get_term("settle").task
        # Use the reference already returned in the policy observation;
        # re-evaluate the physical spring on EVERY physics substep.
        c.step(self.substep)
        self._entity.write_external_wrench_to_sim(c.force_apply_buffer, c.torque_apply_buffer)
        idx = (self.delay - self.substep + self._env.cfg.decimation - 1) // self._env.cfg.decimation
        delayed_idx = idx.unsqueeze(-1).expand(-1, 1, self.action_dim)
        delayed = self.buffer.take_along_dim(delayed_idx, dim=1).squeeze(1)
        self.applied.lerp_(delayed, self.alpha)
        target = self._offset + self.applied * self._scale
        boot_target = c.target_joint_pos_obs()[:, self._target_ids] if getattr(c, "carry_pose_enabled", False) else self.base_offset
        target = torch.where(self.boot_delay > 0, boot_target, target)
        self.boot_delay.sub_(1).clamp_min_(0)
        self._entity.set_joint_position_target(
            target - self._entity.data.encoder_bias[:, self._target_ids],
            joint_ids=self._target_ids,
        )
        proprio = self._env.command_manager.get_term("settle").proprio
        proprio.ema_velocity.lerp_(self._entity.data.root_link_lin_vel_w, .2)
        self.last_substep_velocity.copy_(self._entity.data.joint_vel)
        self.last_substep_position.copy_(self._entity.data.joint_pos)
        self.substep += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "buffer"):
            return
        self.buffer[env_ids] = 0
        self.applied[env_ids] = 0
        self.last_substep_velocity[env_ids] = 0
        self.last_substep_position[env_ids] = self._entity.data.joint_pos[env_ids]
        count = self.applied[env_ids].shape[0]
        self.delay[env_ids] = torch.randint(0, self.cfg.max_delay + 1, (count, 1), device=self.device)
        self.boot_delay[env_ids] = self.delay[env_ids]
        self.alpha[env_ids] = .9
        self._offset[env_ids] = self.base_offset[env_ids] + torch.empty_like(self._offset[env_ids]).uniform_(*self.cfg.joint_offset_range)
