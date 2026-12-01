"""Explicit link-origin / world-wrench bridge for the SETTLE task equations."""

import re
from types import SimpleNamespace

import torch


def quat_apply(quat, vec):
    xyz, w = quat[..., 1:], quat[..., :1]
    xyz, vec = torch.broadcast_tensors(xyz, vec)
    t = torch.cross(xyz, vec, dim=-1) * 2
    return vec + w * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inverse(quat, vec):
    xyz, w = quat[..., 1:], quat[..., :1]
    xyz, vec = torch.broadcast_tensors(xyz, vec)
    t = torch.cross(xyz, vec, dim=-1) * 2
    return vec - w * t + torch.cross(xyz, t, dim=-1)


class EntityData:
    ALIASES = {
        "root_state_w": "root_link_state_w",
        "root_pos_w": "root_link_pos_w",
        "root_quat_w": "root_link_quat_w",
        "root_lin_vel_w": "root_link_lin_vel_w",
        "root_ang_vel_w": "root_link_ang_vel_w",
        "root_lin_vel_b": "root_link_lin_vel_b",
        "root_ang_vel_b": "root_link_ang_vel_b",
        "body_pos_w": "body_link_pos_w",
        "body_quat_w": "body_link_quat_w",
        "body_lin_vel_w": "body_link_lin_vel_w",
        "applied_torque": "qfrc_actuator",
    }

    def __init__(self, entity):
        self.entity = entity

    def __getattr__(self, name):
        if name == "root_state_w":
            d = self.entity.data
            return torch.cat([d.root_link_pose_w, d.root_link_vel_w], -1)
        return getattr(self.entity.data, self.ALIASES.get(name, name))


class EntityBridge:
    def __init__(self, entity):
        self.entity = entity
        self.data = EntityData(entity)
        self.has_external_wrench = False

    def __getattr__(self, name):
        return getattr(self.entity, name)


class ContactBridge:
    def __init__(self, sensor, names):
        self.sensor, self.body_names = sensor, names

    @property
    def data(self):
        d = self.sensor.data
        return SimpleNamespace(
            net_forces_w=d.force, last_air_time=d.last_air_time,
            current_contact_time=d.current_contact_time,
        )

    def find_bodies(self, pattern):
        ids = [i for i, n in enumerate(self.body_names) if re.fullmatch(pattern, n)]
        return ids, [self.body_names[i] for i in ids]

    def compute_first_contact(self, dt):
        return self.sensor.compute_first_contact(dt)


class Command:
    """The simulator-independent portion of the original Command base."""

    def __init__(self, env):
        self.env = env
        self.asset = env.scene["robot"]
        self.init_root_state = self.asset.data.default_root_state.clone()
        self.init_joint_pos = self.asset.data.default_joint_pos.clone()
        self.init_joint_vel = self.asset.data.default_joint_vel.clone()

    @property
    def num_envs(self):
        return self.env.num_envs

    @property
    def device(self):
        return self.env.device
