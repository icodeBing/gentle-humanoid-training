"""Read-only, control-rate G1 leg diagnostics, independent of Isaac imports."""
import csv
import json
import re
from pathlib import Path

import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).copy()


def quaternion_rpy(quaternion):
    """Quaternion wxyz -> roll/pitch/yaw, radians, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    q = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid link orientation quaternion in gait recording")
    w, x, y, z = q / norm
    return np.array([
        np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        np.arcsin(np.clip(2 * (w*y - z*x), -1, 1)),
        np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    ])


def _rotation(quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _relative_quaternion(parent, child):
    """Conjugate(parent) * child (wxyz)."""
    pw, px, py, pz = parent
    cw, cx, cy, cz = child
    return np.array([
        pw*cw + px*cx + py*cy + pz*cz,
        pw*cx - px*cw - py*cz + pz*cy,
        pw*cy + px*cz - py*cw - pz*cx,
        pw*cz - px*cy + py*cx - pz*cw,
    ])


class GaitRecorder:
    """Record one selected environment after each executed control interval.

    begin_step() snapshots positions before physics; capture() reads end-of-step
    state, the final substep's applied joint target/torque, and contact timers.
    It never updates actions, observations, rewards, or sensor configuration.
    """

    def __init__(self, base_env, env_index=0, metadata=None):
        self.env = base_env
        self.asset = base_env.scene["robot"]
        self.sensor = base_env.scene["contact_forces"]
        self.index = int(env_index)
        self.dt = float(base_env.step_dt)
        if self.dt <= 0:
            raise ValueError("Gait recording requires a positive control interval")
        self.joint_ids = [i for i, name in enumerate(self.asset.joint_names)
                          if re.fullmatch(r"(left|right)_(hip|knee|ankle).*_joint", name)]
        for side in ("left", "right"):
            if not any(self.asset.joint_names[i].startswith(side + "_") for i in self.joint_ids):
                raise ValueError(f"Gait recording found no {side} leg joints")
        self.body_ids = {name: self.asset.body_names.index(name) for name in (
            "pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link")}
        # Sensor order is independent of the articulation body's order.
        self.sensor_ids = {side: self.sensor.body_names.index(f"{side}_ankle_roll_link")
                           for side in ("left", "right")}
        self.event_methods = {
            "touchdown": callable(getattr(self.sensor, "compute_first_contact", None)),
            "liftoff": callable(getattr(self.sensor, "compute_first_air", None)),
        }
        self.rows = []
        self.start_positions = None
        self.previous_contact = self._contacts()
        self.metadata = dict(metadata or {})

    def _contacts(self):
        return {side: bool(_array(self.sensor.data.current_contact_time[self.index, sid]) > 0)
                for side, sid in self.sensor_ids.items()}

    def begin_step(self):
        self.start_positions = _array(self.asset.data.body_pos_w[self.index])

    @staticmethod
    def _vector(row, prefix, values, unit):
        row.update({f"{prefix}_{axis}_{unit}": float(value) for axis, value in zip("xyz", values)})

    @staticmethod
    def _orientation(row, prefix, quaternion):
        row.update({f"{prefix}_quat_{axis}": float(value)
                    for axis, value in zip("wxyz", quaternion)})
        row.update({f"{prefix}_{axis}_rad": float(value)
                    for axis, value in zip(("roll", "pitch", "yaw"), quaternion_rpy(quaternion))})

    def capture(self, step, terminated=False, truncated=False):
        if self.start_positions is None:
            raise RuntimeError("Call GaitRecorder.begin_step before the physics interval")
        data, sd, index = self.asset.data, self.sensor.data, self.index
        positions = _array(data.body_pos_w[index])
        orientations = _array(data.body_quat_w[index])
        # Explicit link velocity, never body_lin_vel_w (which is COM in Isaac).
        velocities = _array(data.body_link_lin_vel_w[index])
        angular = _array(data.body_ang_vel_w[index])
        fd = (positions - self.start_positions) / self.dt
        pelvis_id = self.body_ids["pelvis"]
        pelvis_q = orientations[pelvis_id]
        # Also validate before using the rotation matrix in local positions.
        quaternion_rpy(pelvis_q)
        pelvis_rotation = _rotation(pelvis_q)
        row = dict(step=int(step), interval_start_s=round(step*self.dt, 6),
                   time_s=round((step+1)*self.dt, 6), env_index=index,
                   terminated=int(terminated), truncated=int(truncated))
        joint_fields = {"pos_rad": _array(data.joint_pos[index]),
                        "target_rad": _array(data.joint_pos_target[index]),
                        "default_rad": _array(data.default_joint_pos[index]),
                        "vel_rad_s": _array(data.joint_vel[index]),
                        "applied_torque_Nm": _array(data.applied_torque[index])}
        for jid in self.joint_ids:
            name = self.asset.joint_names[jid]
            for suffix, values in joint_fields.items():
                row[f"{name}_{suffix}"] = float(values[jid])

        for name, prefix in (("pelvis", "pelvis_w"), ("torso_link", "torso_w")):
            bid = self.body_ids[name]
            self._orientation(row, prefix, orientations[bid])
            self._vector(row, prefix + "_pos", positions[bid], "m")
            self._vector(row, prefix + "_lin_vel", velocities[bid], "m_s")
            self._vector(row, prefix + "_ang_vel", angular[bid], "rad_s")
        self._orientation(row, "torso_pelvis", _relative_quaternion(
            pelvis_q, orientations[self.body_ids["torso_link"]]))
        contact = self._contacts()
        first_contact = (_array(self.sensor.compute_first_contact(self.dt)[index])
                         if self.event_methods["touchdown"] else None)
        first_air = (_array(self.sensor.compute_first_air(self.dt)[index])
                     if self.event_methods["liftoff"] else None)
        for side, sid in self.sensor_ids.items():
            bid = self.body_ids[f"{side}_ankle_roll_link"]
            prefix = side + "_foot"
            self._vector(row, prefix + "_pos_w", positions[bid], "m")
            self._vector(row, prefix + "_pos_pelvis", pelvis_rotation.T @ (positions[bid]-positions[pelvis_id]), "m")
            self._orientation(row, prefix + "_w", orientations[bid])
            self._orientation(row, prefix + "_pelvis", _relative_quaternion(pelvis_q, orientations[bid]))
            self._vector(row, prefix + "_lin_vel_w", velocities[bid], "m_s")
            self._vector(row, prefix + "_lin_vel_fd_w", fd[bid], "m_s")
            self._vector(row, prefix + "_ang_vel_w", angular[bid], "rad_s")
            force = _array(sd.net_forces_w[index, sid])
            self._vector(row, prefix + "_contact_force_w", force, "N")
            row[prefix + "_contact_force_norm_N"] = float(np.linalg.norm(force))
            row[prefix + "_contact"] = int(contact[side])
            row[prefix + "_touchdown"] = int(first_contact[sid] if first_contact is not None
                                             else contact[side] and not self.previous_contact[side])
            row[prefix + "_liftoff"] = int(first_air[sid] if first_air is not None
                                           else not contact[side] and self.previous_contact[side])
            for label in ("current_contact_time", "current_air_time", "last_contact_time", "last_air_time"):
                row[f"{prefix}_{label}_s"] = float(_array(getattr(sd, label)[index, sid]))
        row["double_support"] = int(all(contact.values()))
        row["single_support"] = int(sum(contact.values()) == 1)
        row["flight"] = int(not any(contact.values()))
        separation = pelvis_rotation.T @ (
            positions[self.body_ids["left_ankle_roll_link"]]-positions[self.body_ids["right_ankle_roll_link"]])
        self._vector(row, "left_minus_right_foot_pelvis", separation, "m")
        self.rows.append(row)
        self.previous_contact = contact
        self.start_positions = None

    def save(self, directory, stamp):
        if not self.rows:
            return None
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"gait-{stamp}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        metadata = dict(
            schema_version=1, control_dt_s=self.dt, physics_dt_s=float(self.env.physics_dt),
            sample_rate_hz=1/self.dt, env_index=self.index, rows=len(self.rows),
            source=self.metadata, joint_names=[self.asset.joint_names[i] for i in self.joint_ids],
            foot_links={side: f"{side}_ankle_roll_link" for side in self.sensor_ids},
            orientation="quaternion wxyz; roll/pitch/yaw decomposition R=Rz(yaw)Ry(pitch)Rx(roll); radians; yaw wraps at +/-pi",
            frames="*_w: world; *_pelvis: relative to current pelvis; positions/velocities at link origin",
            joint_target="joint_pos_target after physics: final substep target after action delay/filter/boot protection, not raw policy output",
            torque="applied_torque of final physics substep (simulated, not a sensor measurement or interval average)",
            contact_force="net_forces_w: resultant world-frame contact force on the foot link at sensor sample, not COP/pressure map or actuator force",
            foot_height="ankle link origin z, not sole clearance",
            timing="state after interval; finite difference uses before/after positions; instantaneous velocities and forces are not interval averages",
            contact_events={name: ("sensor first-event query over control dt" if enabled else "sampled contact-state transition")
                            for name, enabled in self.event_methods.items()},
            contact_event_limits="control-rate recording can miss events shorter than control_dt; timer fields come from the contact sensor; initial contact may be a touchdown",
            terminal="terminal row is captured before reset; flags match motion CSV; settle replay stops at first episode end",
        )
        path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        return path
