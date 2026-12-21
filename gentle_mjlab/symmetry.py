"""Exact X-Z plane left-right mirror symmetry transforms for G1 SETTLE."""

from __future__ import annotations

import torch


def _mirror_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    if "_left_" in name:
        return name.replace("_left_", "_right_", 1)
    if "_right_" in name:
        return name.replace("_right_", "_left_", 1)
    return name


def build_joint_mirror(joint_names: list[str] | tuple[str, ...]) -> tuple[list[int], list[float]]:
    """Build (index_perm, sign_vec) for mirroring G1 joint values across the X-Z plane.

    On G1, all pitch/knee/elbow axes are +Y (mirror sign +1.0) and all roll/yaw
    axes are +X/+Z (mirror sign -1.0).
    """
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    perm, signs = [], []
    for name in joint_names:
        partner = _mirror_name(name)
        if partner not in name_to_idx:
            raise ValueError(f"No mirror partner {partner!r} found for joint {name!r}")
        perm.append(name_to_idx[partner])
        signs.append(-1.0 if ("roll" in name or "yaw" in name) else 1.0)
    return perm, signs


def build_body_swap(body_names: list[str] | tuple[str, ...]) -> list[int]:
    """Build index permutation swapping left_* and right_* bodies."""
    name_to_idx = {name: i for i, name in enumerate(body_names)}
    perm = []
    for name in body_names:
        partner = _mirror_name(name)
        if partner not in name_to_idx:
            raise ValueError(f"No mirror partner {partner!r} found for body {name!r}")
        perm.append(name_to_idx[partner])
    return perm


class G1SettleMirrorHelper:
    """Applies exact physical X-Z mirror transforms to G1 SETTLE obs & actions."""

    def __init__(
        self,
        joint_names: list[str] | tuple[str, ...],
        force_body_names: list[str] | tuple[str, ...],
        height_body_names: list[str] | tuple[str, ...],
        foot_contact_names: list[str] | tuple[str, ...],
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.num_joints = len(joint_names)
        self.num_force_bodies = len(force_body_names)
        self.num_height_bodies = len(height_body_names)
        self.num_foot_contacts = len(foot_contact_names)

        j_perm, j_signs = build_joint_mirror(joint_names)
        self.joint_perm = torch.tensor(j_perm, device=self.device, dtype=torch.long)
        self.joint_signs = torch.tensor(j_signs, device=self.device, dtype=torch.float32)
        self.force_swap = torch.tensor(build_body_swap(force_body_names), device=self.device, dtype=torch.long)
        self.height_swap = torch.tensor(build_body_swap(height_body_names), device=self.device, dtype=torch.long)
        self.foot_swap = torch.tensor(build_body_swap(foot_contact_names), device=self.device, dtype=torch.long)

        self.vec_lin = torch.tensor((1.0, -1.0, 1.0), device=self.device, dtype=torch.float32)
        self.vec_ang = torch.tensor((-1.0, 1.0, -1.0), device=self.device, dtype=torch.float32)
        self.heading_signs = torch.tensor((1.0, -1.0), device=self.device, dtype=torch.float32)
        self.yield_signs = torch.tensor((1.0, -1.0, 1.0, 1.0, -1.0), device=self.device, dtype=torch.float32)

    @classmethod
    def from_env(cls, env, device: str | torch.device | None = None) -> "G1SettleMirrorHelper":
        robot = env.scene["robot"]
        task = env.command_manager.get_term("settle").task
        sensor = env.scene["feet_ground_contact"]
        joint_names = list(robot.joint_names)
        force_body_names = [robot.body_names[int(i)] for i in task.force_apply_idx_asset]
        height_ids, _ = robot.find_bodies(("pelvis", "torso_link", ".*ankle_roll_link"))
        height_body_names = [robot.body_names[int(i)] for i in height_ids]
        foot_contact_names = list(getattr(sensor, "primary_names", ("left_ankle_roll_link", "right_ankle_roll_link")))
        return cls(
            joint_names=joint_names,
            force_body_names=force_body_names,
            height_body_names=height_body_names,
            foot_contact_names=foot_contact_names,
            device=device or env.device,
        )

    def _mirror_joints(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(-1, self.joint_perm) * self.joint_signs

    def _mirror_joint_frames(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        j = self.num_joints
        return self._mirror_joints(x.reshape(*x.shape[:-1], frames, j)).reshape_as(x)

    def _mirror_vec_frames(self, x: torch.Tensor, frames: int, signs: torch.Tensor) -> torch.Tensor:
        return (x.reshape(*x.shape[:-1], frames, 3) * signs).reshape_as(x)

    def _mirror_force_block(self, x: torch.Tensor) -> torch.Tensor:
        k = self.num_force_bodies
        reshaped = x.reshape(*x.shape[:-1], k, 3)
        return (reshaped.index_select(-2, self.force_swap) * self.vec_lin).reshape_as(x)

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self._mirror_joints(actions)

    def mirror_policy(self, policy: torch.Tensor) -> torch.Tensor:
        j = self.num_joints
        out = policy.clone()
        c = 0
        # 1. command (1): safe_force_limit (reflection-invariant)
        c += 1
        # 2. heading_command (2): [cos(h), sin(h)] -> [cos(h), -sin(h)]
        out[..., c:c + 2] = policy[..., c:c + 2] * self.heading_signs
        c += 2
        # 3. target_joint_pos_obs (J)
        out[..., c:c + j] = self._mirror_joints(policy[..., c:c + j])
        c += j
        # 4. target_projected_gravity_b (3)
        out[..., c:c + 3] = policy[..., c:c + 3] * self.vec_lin
        c += 3
        # 5. root_ang_vel_history (5 * 3)
        out[..., c:c + 15] = self._mirror_vec_frames(policy[..., c:c + 15], 5, self.vec_ang)
        c += 15
        # 6. projected_gravity_history (5 * 3)
        out[..., c:c + 15] = self._mirror_vec_frames(policy[..., c:c + 15], 5, self.vec_lin)
        c += 15
        # 7. joint_pos_history (6 * J)
        out[..., c:c + 6 * j] = self._mirror_joint_frames(policy[..., c:c + 6 * j], 6)
        c += 6 * j
        # 8. prev_actions (3 * J)
        out[..., c:c + 3 * j] = self._mirror_joint_frames(policy[..., c:c + 3 * j], 3)
        c += 3 * j
        if c != policy.shape[-1]:
            raise ValueError(f"Unexpected policy dim {policy.shape[-1]} != {c} for G1 mirror")
        return out

    def mirror_priv(self, priv: torch.Tensor) -> torch.Tensor:
        j = self.num_joints
        k3 = 3 * self.num_force_bodies
        hb = self.num_height_bodies
        fc = self.num_foot_contacts
        out = priv.clone()
        c = 0
        # 1. force_priv: 4 x (K, 3) + 3 x (3,)
        for _ in range(4):
            out[..., c:c + k3] = self._mirror_force_block(priv[..., c:c + k3])
            c += k3
        out[..., c:c + 9] = self._mirror_vec_frames(priv[..., c:c + 9], 3, self.vec_lin)
        c += 9
        # 2. yield_command (5): [vel_b(3), cos(h), sin(h)]
        out[..., c:c + 5] = priv[..., c:c + 5] * self.yield_signs
        c += 5
        # 3. body_height (hb)
        out[..., c:c + hb] = priv[..., c:c + hb].index_select(-1, self.height_swap)
        c += hb
        # 4. contact_forces (fc, 3)
        cf = priv[..., c:c + 3 * fc].reshape(*priv.shape[:-1], fc, 3)
        out[..., c:c + 3 * fc] = (cf.index_select(-2, self.foot_swap) * self.vec_lin).reshape(*priv.shape[:-1], 3 * fc)
        c += 3 * fc
        # 5. ema velocity (3)
        out[..., c:c + 3] = priv[..., c:c + 3] * self.vec_lin
        c += 3
        # 6. linvel history (5 * 3)
        out[..., c:c + 15] = self._mirror_vec_frames(priv[..., c:c + 15], 5, self.vec_lin)
        c += 15
        # 7. angvel history (9 * 3)
        out[..., c:c + 27] = self._mirror_vec_frames(priv[..., c:c + 27], 9, self.vec_ang)
        c += 27
        # 8. gravity history (9 * 3)
        out[..., c:c + 27] = self._mirror_vec_frames(priv[..., c:c + 27], 9, self.vec_lin)
        c += 27
        # 9. joint history (9 * J)
        out[..., c:c + 9 * j] = self._mirror_joint_frames(priv[..., c:c + 9 * j], 9)
        c += 9 * j
        # 10. applied_action (J)
        out[..., c:c + j] = self._mirror_joints(priv[..., c:c + j])
        c += j
        # 11. applied_torque (J)
        out[..., c:c + j] = self._mirror_joints(priv[..., c:c + j])
        c += j
        if c != priv.shape[-1]:
            raise ValueError(f"Unexpected priv dim {priv.shape[-1]} != {c} for G1 mirror")
        return out

    @torch.no_grad()
    def mirror_obs(self, obs):
        mirrored = obs.clone() if hasattr(obs, "clone") else dict(obs)
        if "policy" in obs:
            mirrored["policy"] = self.mirror_policy(obs["policy"])
        if "priv" in obs:
            mirrored["priv"] = self.mirror_priv(obs["priv"])
        if "oracle_velocity" in obs:
            mirrored["oracle_velocity"] = obs["oracle_velocity"] * self.vec_lin
        return mirrored
