"""Sparse histories matching the source's policy/privileged split."""

import torch

from .compat import quat_apply_inverse


# Schema 1 exposed root linear velocity in the student's policy group.
SETTLE_SCHEMA = 2
SETTLE_TASK_REVISION = 13  # arm anti-jitter (idle/nullspace/vel), feet_yaw_alignment, and mirror symmetry


class Proprioception:
    def __init__(self, env):
        self.env = env
        n, j = env.num_envs, env.scene["robot"].num_joints
        self.history = {k: torch.zeros(n, 9, d, device=env.device)
                        for k, d in (("lin", 3), ("ang", 3), ("gravity", 3), ("joint", j))}
        self.noisy = {k: torch.zeros_like(v) for k, v in self.history.items()}
        self.ema_velocity = torch.zeros(n, 3, device=env.device)
        self.noise_enabled = True

    def update(self, env_ids=None, reset_ids=None):
        d = self.env.scene["robot"].data
        ids = slice(None) if env_ids is None else env_ids
        action = self.env.action_manager.get_term("joint_pos")
        joint = (action.last_substep_position + d.joint_pos) * .5
        if reset_ids is not None and len(reset_ids):
            joint[reset_ids] = d.joint_pos[reset_ids]
        values = {"lin": d.root_link_lin_vel_b, "ang": d.root_link_ang_vel_b,
                  "gravity": d.projected_gravity_b,
                  "joint": joint}
        stds = {"lin": .02, "ang": .05, "gravity": .01, "joint": .005}
        for key, value in values.items():
            noisy = value + torch.randn_like(value).clamp(-3., 3.) * stds[key] if self.noise_enabled else value
            if key == "gravity":
                noisy = torch.nn.functional.normalize(noisy, dim=-1)
            for buf, frame in ((self.history[key], value), (self.noisy[key], noisy)):
                buf[ids] = buf[ids].roll(1, dims=1)
                buf[ids, 0] = frame[ids]
                if reset_ids is not None and len(reset_ids):
                    buf[reset_ids] = frame[reset_ids, None, :]
        if reset_ids is not None:
            self.ema_velocity[reset_ids] = 0


def get_task(env):
    return env.command_manager.get_term("settle").task


def proprioception(env, privileged=False):
    term = env.command_manager.get_term("settle")
    c, p = term.task, term.proprio
    n = env.num_envs
    h = p.history if privileged else p.noisy
    action = env.action_manager.get_term("joint_pos")
    # Source joint histories are absolute angles minus the randomized motor
    # offset; the nominal pose is already a separate policy observation.
    bias = torch.zeros_like(env.scene["robot"].data.joint_pos)
    bias[:, action.target_ids] = action.offset - action.base_offset

    def select(key, steps):
        value = h[key][:, steps]
        if key == "joint":
            value = value - bias[:, None, :]
        return value.reshape(n, -1)
    if not privileged:
        return torch.cat([
            c.command(), c.heading_command(), c.target_joint_pos_obs(),
            c.target_projected_gravity_b(), select("ang", [0, 1, 2, 3, 4]),
            select("gravity", [0, 1, 2, 3, 4]), select("joint", [0, 1, 2, 3, 4, 8]),
            action.buffer.reshape(n, -1),
        ], -1)
    ids, _ = env.scene["robot"].find_bodies(("pelvis", "torso_link", ".*ankle_roll_link"))
    forces = env.scene["feet_ground_contact"].data.force_history.mean(2)
    weight = env.sim.mj_model.body_mass.sum() * 9.81
    # Only the teacher encoder and critic can access true velocity/its history.
    ema = quat_apply_inverse(c.asset.data.root_quat_w, p.ema_velocity)
    return torch.cat([
        c.force_priv(), c.yield_command(), c.asset.data.body_pos_w[:, ids, 2],
        (forces / weight).clamp(-10, 10).reshape(n, -1), ema,
        select("lin", [0, 1, 2, 3, 4]),
        select("ang", list(range(9))), select("gravity", list(range(9))),
        select("joint", list(range(9))), action.applied,
        env.scene["robot"].data.qfrc_actuator,
    ], -1)


def critic_error(env):
    return get_task(env)._cum_error


def auxiliary_targets(env):
    """Last applied interaction resultant and current link velocity in the root frame."""
    c = get_task(env)
    force_w = c.force_applied_w.sum(dim=1)
    force_b = quat_apply_inverse(c.asset.data.root_quat_w, force_w)
    # The task thresholds horizontal world force, even when the pelvis tilts.
    # before_update() may already have sampled the NEXT event's safe limit.
    safe = c._reward_value("safe", c.safe_force_limit)
    over = force_w[:, :2].norm(dim=-1, keepdim=True) > safe
    return torch.cat((force_b, c.asset.data.root_lin_vel_b[:, :2], over), dim=-1)


def oracle_velocity(env):
    return get_task(env).asset.data.root_lin_vel_b
