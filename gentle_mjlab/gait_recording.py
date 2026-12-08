"""Read-only G1 gait logging for mjlab replay; no simulator imports."""

import csv
import json
from pathlib import Path

import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).copy()


def quaternion_rpy(quaternion):
    """wxyz quaternion -> radians, R = Rz(yaw) Ry(pitch) Rx(roll)."""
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
    pw, px, py, pz = parent
    cw, cx, cy, cz = child
    return np.array([
        pw*cw + px*cx + py*cy + pz*cz,
        pw*cx - px*cw - py*cz + pz*cy,
        pw*cy + px*cz - py*cw - pz*cx,
        pw*cz - px*cy + py*cx - pz*cw,
    ])


class GaitLog:
    """Stream one row after each control interval, including the terminal row.

    Uses the existing feet sensor, joint targets and actuator forces. It does
    not call forward(), change sensor configuration or modify controller state.
    """

    LEG_JOINTS = tuple(f"{side}_{joint}_joint" for side in ("left", "right")
                       for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                                     "ankle_pitch", "ankle_roll"))
    TIMERS = ("current_contact_time", "current_air_time", "last_contact_time", "last_air_time")

    def __init__(self, path, env, source=None, *, feet=None):
        self.robot = env.scene["robot"]
        self.sensor = env.scene["feet_ground_contact"]
        self.feet = feet
        self.dt = float(env.step_dt)
        if self.dt <= 0 or not np.isfinite(self.dt):
            raise ValueError("Gait recording requires a positive finite control interval")
        self.joint_ids = {name: self.robot.joint_names.index(name) for name in self.LEG_JOINTS}
        self.body_ids = {name: self.robot.body_names.index(name) for name in (
            "pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link")}
        # ContactSensor primary order is independent of robot body order.
        self.sensor_ids = {side: self.sensor.primary_names.index(f"{side}_ankle_roll_link")
                           for side in ("left", "right")}
        if self.sensor.cfg.reduce != "netforce" or self.sensor.cfg.num_slots != 1:
            raise ValueError("Gait recording requires the existing netforce, one-slot feet sensor")
        if not self.sensor.cfg.track_air_time:
            raise ValueError("Gait recording requires feet contact/air timers")
        self.start_positions = None
        self.rows = 0
        self.path = Path(path)
        self.metadata_path = self.path.with_suffix(".json")
        if self.metadata_path.exists():
            raise FileExistsError(self.metadata_path)
        self.metadata = dict(
            schema_version=2 if feet is not None else 1,
            control_dt_s=self.dt, physics_dt_s=float(env.physics_dt),
            sample_rate_hz=1/self.dt, env_index=0, source=dict(source or {}),
            joint_names=list(self.joint_ids), foot_links={
                side: f"{side}_ankle_roll_link" for side in self.sensor_ids},
            sensor_primary_indices=self.sensor_ids,
            orientation="quaternion wxyz; radians; R=Rz(yaw)Ry(pitch)Rx(roll); yaw wraps at +/-pi",
            frames="*_w: world; *_pelvis: relative to current pelvis; positions/velocities at link origin",
            joint_target="joint_pos_target: final substep target after delay, filtering, boot protection and encoder-bias correction; not raw policy output",
            torque="qfrc_actuator: sampled simulator actuator generalized joint force (Nm for G1 hinges); not passive/contact force, raw effort command, or interval average",
            contact_force="feet_ground_contact.force: raw world-frame netforce for ankle primary vs terrain secondary; no sign correction (compressive z can be negative); use contact/timers for contact state; not external hand load, COP or sole pressure",
            foot_height="ankle link origin z, not sole clearance",
            timing="post env.step snapshot without extra forward(); mjlab refreshes kinematics/actuator forces after integration; contact timers use physics-substep sensor updates, which can lag refreshed state by one physics_dt",
            contact_events="touchdown/liftoff use compute_first_contact/compute_first_air over control_dt; *_contact is current_contact_time>0; initial contact may count as touchdown",
            contact_event_limits="50 Hz by default; transitions that begin and end between rows may be missed; timers reflect native sensor semantics, not interpolated event timestamps",
            terminal="auto_reset=False; final state recorded before stopping; terminated/truncated match forces.csv",
        )
        if feet is not None:
            self.metadata["sole_metrics"] = (
                "sole_clearance_m: lowest foot capsule surface above the plane; negative is penetration. "
                "sole_xy_speed_m_s: horizontal speed near the lowest surface, an estimate of potential slip; "
                "interpret as stance slip only while bearing weight. "
                "normal_load_body_weight: absolute vertical ground load divided by nominal body weight."
            )
        self.file = self.path.open("x", newline="")
        self.writer = None

    def begin_step(self):
        self.start_positions = _array(self.robot.data.body_link_pos_w[0])

    @staticmethod
    def _vector(row, prefix, values, unit):
        row.update({f"{prefix}_{axis}_{unit}": float(value) for axis, value in zip("xyz", values)})

    @staticmethod
    def _orientation(row, prefix, quaternion):
        row.update({f"{prefix}_quat_{axis}": float(value)
                    for axis, value in zip("wxyz", quaternion)})
        row.update({f"{prefix}_{axis}_rad": float(value)
                    for axis, value in zip(("roll", "pitch", "yaw"), quaternion_rpy(quaternion))})

    def write(self, step, terminated=False, truncated=False):
        if self.start_positions is None:
            raise RuntimeError("Call GaitLog.begin_step before the physics interval")
        data, sd = self.robot.data, self.sensor.data
        positions = _array(data.body_link_pos_w[0])
        orientations = _array(data.body_link_quat_w[0])
        velocities = _array(data.body_link_lin_vel_w[0])
        angular = _array(data.body_link_ang_vel_w[0])
        fd = (positions - self.start_positions) / self.dt
        pelvis_id = self.body_ids["pelvis"]
        pelvis_q = orientations[pelvis_id]
        quaternion_rpy(pelvis_q)  # Validate before forming its rotation matrix.
        pelvis_rotation = _rotation(pelvis_q)
        row = dict(step=int(step), interval_start_s=step*self.dt,
                   time_s=(step+1)*self.dt, env_index=0,
                   terminated=int(terminated), truncated=int(truncated))
        joint_fields = {"pos_rad": _array(data.joint_pos[0]),
                        "target_rad": _array(data.joint_pos_target[0]),
                        "default_rad": _array(data.default_joint_pos[0]),
                        "vel_rad_s": _array(data.joint_vel[0]),
                        "actuator_torque_Nm": _array(data.qfrc_actuator[0])}
        for name, jid in self.joint_ids.items():
            for suffix, values in joint_fields.items():
                row[f"{name}_{suffix}"] = float(values[jid])
            row[f"{name}_target_error_rad"] = float(
                joint_fields["target_rad"][jid] - joint_fields["pos_rad"][jid])

        for name, prefix in (("pelvis", "pelvis_w"), ("torso_link", "torso_w")):
            bid = self.body_ids[name]
            self._orientation(row, prefix, orientations[bid])
            self._vector(row, prefix + "_pos", positions[bid], "m")
            self._vector(row, prefix + "_lin_vel", velocities[bid], "m_s")
            self._vector(row, prefix + "_ang_vel", angular[bid], "rad_s")
        self._orientation(row, "torso_pelvis", _relative_quaternion(
            pelvis_q, orientations[self.body_ids["torso_link"]]))
        first_contact = _array(self.sensor.compute_first_contact(self.dt)[0])
        first_air = _array(self.sensor.compute_first_air(self.dt)[0])
        if self.feet is not None:
            sole = {key: _array(value[0]) for key, value in zip(
                ("sole_clearance_m", "sole_xy_speed_m_s", "normal_load_body_weight"),
                self.feet.sample()[:3], strict=True)}
        contact = {}
        for foot_idx, (side, sid) in enumerate(self.sensor_ids.items()):
            bid = self.body_ids[f"{side}_ankle_roll_link"]
            prefix = side + "_foot"
            self._vector(row, prefix + "_pos_w", positions[bid], "m")
            self._vector(row, prefix + "_pos_pelvis", pelvis_rotation.T @ (positions[bid]-positions[pelvis_id]), "m")
            self._orientation(row, prefix + "_w", orientations[bid])
            self._orientation(row, prefix + "_pelvis", _relative_quaternion(pelvis_q, orientations[bid]))
            self._vector(row, prefix + "_lin_vel_w", velocities[bid], "m_s")
            self._vector(row, prefix + "_lin_vel_fd_w", fd[bid], "m_s")
            self._vector(row, prefix + "_ang_vel_w", angular[bid], "rad_s")
            force = _array(sd.force[0, sid])
            self._vector(row, prefix + "_contact_force_w", force, "N")
            row[prefix + "_contact_force_norm_N"] = float(np.linalg.norm(force))
            if self.feet is not None:
                row.update({f"{prefix}_{key}": values[foot_idx] for key, values in sole.items()})
            contact[side] = bool(sd.current_contact_time[0, sid] > 0)
            row[prefix + "_contact"] = int(contact[side])
            row[prefix + "_touchdown"] = int(first_contact[sid])
            row[prefix + "_liftoff"] = int(first_air[sid])
            for label in self.TIMERS:
                row[f"{prefix}_{label}_s"] = float(getattr(sd, label)[0, sid])
        row["double_support"] = int(all(contact.values()))
        row["single_support"] = int(sum(contact.values()) == 1)
        row["flight"] = int(not any(contact.values()))
        self._vector(row, "left_minus_right_foot_pelvis", pelvis_rotation.T @ (
            positions[self.body_ids["left_ankle_roll_link"]]-positions[self.body_ids["right_ankle_roll_link"]]), "m")
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.rows += 1
        self.start_positions = None

    def close(self):
        if not self.file.closed:
            self.file.close()
            self.metadata_path.write_text(json.dumps(
                {**self.metadata, "rows": self.rows}, ensure_ascii=False, indent=2))
