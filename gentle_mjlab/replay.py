"""Checkpoint and recording helpers for SETTLE evaluation (no simulator import)."""

import csv
import math
from pathlib import Path

import numpy as np

from .observations import SETTLE_SCHEMA


BODY_ALIASES = {
    "left_hand_mimic": "left_wrist_yaw_link",
    "right_hand_mimic": "right_wrist_yaw_link",
}
COLORS = ((1., .3, .2, 1.), (.2, .65, 1., 1.), (.3, 1., .4, 1.))


def checkpoint_phase(checkpoint, joint_names):
    if not isinstance(checkpoint, dict) or checkpoint.get("settle_schema") != SETTLE_SCHEMA:
        raise ValueError(f"Expected a mjlab SETTLE schema {SETTLE_SCHEMA} checkpoint_final.pt/model_*.pt; "
                         "Isaac checkpoints and exported student_policy.pt are not accepted here")
    phase = checkpoint.get("settle_phase")
    if phase not in {"train", "adapt", "finetune"}:
        raise ValueError(f"Unknown checkpoint phase: {phase!r}")
    if checkpoint.get("joint_names") != list(joint_names):
        raise ValueError("Checkpoint joint names/order do not match the mjlab robot")
    if "actor_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no actor_state_dict")
    return phase


def replay_gait_enabled(saved, current, checkpoint):
    """Keep the original reward behavior when replaying pre-gait models."""
    if saved is None:
        return checkpoint.get("settle_task_revision", 0) >= 3
    if any(saved.get(key) != current.get(key) for key in ("command", "observation", "action", "reward")):
        raise ValueError("task.yaml beside checkpoint differs from this checkout; use its training code/config")
    if "mjlab_gait" not in saved:
        return False
    if saved["mjlab_gait"] != current["mjlab_gait"]:
        raise ValueError("mjlab_gait settings differ from training; use the checkpoint's training config")
    if saved.get("mjlab_posture") != current.get("mjlab_posture"):
        raise ValueError("mjlab_posture settings differ from training; use the checkpoint's training config")
    return True


def policy_input(obs, phase, variant="implicit"):
    # Never accidentally evaluate a teacher via the student estimator.
    if phase == "train":
        return {"policy": obs["policy"], "priv": obs["priv"]}
    if variant == "oracle":
        return {"policy": obs["policy"], "oracle_velocity": obs["oracle_velocity"]}
    return {"policy": obs["policy"]}


def configure_load(task, args):
    requested = args.settle_force_bodies
    if requested is None and args.settle_force_mode != "random":
        requested = ["left_wrist_yaw_link"]
    names = [BODY_ALIASES.get(name, name) for name in requested] if requested is not None else None
    spring_mode = args.settle_force_mode in {"spring", "pulse"}
    task.set_eval_spring(
        stiffness=args.settle_spring_stiffness if spring_mode else None,
        offset=args.settle_spring_offset if spring_mode else None,
        safe_force=args.settle_safe_force, body_names=names,
        direction=args.settle_force_direction if spring_mode else None,
    )
    if args.settle_force_mode == "stable":
        task.set_eval_stable_force(args.settle_force_magnitude, args.settle_force_direction)
    task.set_eval_force_schedule(args.settle_force_mode, args.settle_force_start,
                                 args.settle_force_end, args.settle_force_ramp)
    # Random evaluation uses the full training distribution, not the initial
    # teacher curriculum. It does not change how a teacher consumes observations.
    task.load_curriculum_scale = 1.
    return names


def draw_forces(visualizer, task, robot):
    env_idx = visualizer.env_idx
    for i, body_id in enumerate(task.force_apply_idx_asset.tolist()):
        force = task.force_applied_w[env_idx, i].detach().cpu().numpy()
        magnitude = float(np.linalg.norm(force))
        if magnitude < .01:
            continue
        # xfrc_applied acts at the body's COM, not its link origin.
        point = robot.data.body_com_pos_w[env_idx, body_id].detach().cpu().numpy()
        visualizer.add_arrow(point, point + force * .015, COLORS[i % len(COLORS)],
                             width=.012, label=f"{robot.body_names[body_id]} {magnitude:.1f} N")


class ReplayLog:
    VECTORS = ("f_applied", "f_expected", "f_interact", "f_drive_ref", "hand_pos_actual", "hand_pos_ref",
               "hand_vel_actual", "hand_vel_ref", "hand_vel_com", "hand_vel_fd", "hand_displacement_b", "hand_displacement_ref_b")

    def __init__(self, path):
        self.file = Path(path).open("w", newline="")
        fields = [
            "time_s", "body", "fx_N", "fy_N", "fz_N", "norm_N", "safe_N",
            "root_x_m", "root_y_m", "root_z_m", "vx_m_s", "vy_m_s",
            "ref_vx_m_s", "ref_vy_m_s", "reward", "terminated", "truncated",
            "hand_velocity_point", "hand_position_error_m", "hand_velocity_error_m_s",
            "applied_expected_error_N", "root_vx_fd_m_s", "root_vy_fd_m_s",
        ]
        fields += [f"{key}_{axis}_{'N' if key.startswith('f_') else 'm_s' if key.startswith('hand_vel') else 'm'}"
                   for key in self.VECTORS for axis in "xyz"]
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()

    @staticmethod
    def capture(task):
        return {key: value.detach().clone() for key, value in dict(
            position=task.force_keypoint_w, velocity=task.force_keypoint_vel_w,
            expected=task.force_expected_w, interact=task.force_interact_w, drive=task.force_drive_w,
            target_b=task.force_keypoint_b, nominal_b=task.nominal_hand_b, safe=task.safe_force_limit,
            point_start=task.asset.data.body_pos_w[:, task.force_apply_idx_asset],
            root_start=task.asset.data.root_pos_w).items()}

    def write(self, time_s, task, robot, reference, reward, terminated, truncated, reference_state=None):
        forces = task.force_applied_w[0].detach().cpu().numpy()
        position = robot.data.root_link_pos_w[0].detach().cpu().tolist()
        velocity = robot.data.root_link_lin_vel_w[0].detach().cpu().tolist()
        target = reference[0].detach().cpu().tolist()
        held = reference_state
        safe = float((held['safe'] if held else task.safe_force_limit)[0, 0])
        ids = task.force_apply_idx_asset
        points = task.asset.data.body_pos_w[:, ids]
        velocities = task.point_velocity_w()[:, ids]
        data = task.asset.data
        com_velocity = getattr(data, 'body_com_lin_vel_w', data.body_lin_vel_w)[:, ids]
        pos_ref = held['position'] if held else task._reward_value('hand_position', task.force_keypoint_w)
        vel_ref = held['velocity'] if held else task._reward_value('hand_velocity', task.force_keypoint_vel_w)
        expected = held['expected'] if held else task._reward_value('expected', task.force_expected_w)
        nominal = held['nominal_b'] if held else task.nominal_hand_b
        target_b = held['target_b'] if held else task._reward_value('hand_position_b', task.force_keypoint_b)
        actual_delta = task._current_hand_b() - nominal
        target_delta = target_b - nominal
        nan = np.full(3, np.nan)
        root_fd = ((data.root_pos_w - held['root_start']) / task.env.step_dt)[0].cpu().numpy() if held else nan
        names = [robot.body_names[i] for i in task.force_apply_idx_asset.tolist()]
        for i, (name, f) in enumerate(zip(names, forces)):
            row = dict(time_s=time_s, body=name, fx_N=float(f[0]), fy_N=float(f[1]),
                fz_N=float(f[2]), norm_N=float(np.linalg.norm(f)), safe_N=safe,
                root_x_m=position[0], root_y_m=position[1], root_z_m=position[2],
                vx_m_s=velocity[0], vy_m_s=velocity[1], ref_vx_m_s=target[0], ref_vy_m_s=target[1],
                reward=reward, terminated=terminated, truncated=truncated,
                hand_velocity_point='link' if getattr(task, 'link_velocity_tracking', False) else 'legacy',
                hand_position_error_m=float((points-pos_ref)[0,i].norm()),
                hand_velocity_error_m_s=float((velocities-vel_ref)[0,i].norm()),
                applied_expected_error_N=float((task.force_applied_w-expected)[0,i].norm()),
                root_vx_fd_m_s=float(root_fd[0]), root_vy_fd_m_s=float(root_fd[1]))
            vectors = dict(f_applied=task.force_applied_w, f_expected=expected,
                f_interact=held['interact'] if held else task.force_interact_w,
                f_drive_ref=held['drive'] if held else task.force_drive_w,
                hand_pos_actual=points, hand_pos_ref=pos_ref,
                hand_vel_actual=velocities, hand_vel_ref=vel_ref, hand_vel_com=com_velocity,
                hand_displacement_b=actual_delta, hand_displacement_ref_b=target_delta)
            for key, values in vectors.items():
                unit = 'N' if key.startswith('f_') else 'm_s' if key.startswith('hand_vel') else 'm'
                for axis, value in zip('xyz', values[0,i].detach().cpu().tolist()):
                    row[f'{key}_{axis}_{unit}'] = value
            fd = ((points-held['point_start'])/task.env.step_dt)[0,i].cpu().numpy() if held else nan
            row.update({f'hand_vel_fd_{axis}_m_s': float(value) for axis,value in zip('xyz',fd)})
            self.writer.writerow(row)

    def close(self):
        self.file.close()


class VideoWriter:
    """Stream frames to ffmpeg; keep memory independent of replay duration."""

    def __init__(self, path, width, height, fps):
        import imageio_ffmpeg

        self.writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps,
            codec="libx264", macro_block_size=1, output_params=["-movflags", "+faststart"])
        self.writer.send(None)
        self.frames = 0

    def write(self, frame, text=None):
        if text:
            from PIL import Image, ImageDraw, ImageFont

            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default(size=18)
            draw.rectangle((8, 8, min(image.width - 8, 960), 20 + 26 * len(text)), fill=(20, 20, 20))
            for i, line in enumerate(text):
                draw.text((18, 14 + i * 26), line, font=font, fill=(245, 245, 245))
            frame = np.asarray(image)
        self.writer.send(np.ascontiguousarray(frame))
        self.frames += 1

    def close(self):
        self.writer.close()


def hud_lines(time_s, phase, task, robot, reference):
    force = task.force_applied_w[0].sum(0).detach().cpu().tolist()
    velocity = robot.data.root_link_lin_vel_w[0].detach().cpu().tolist()
    target = reference[0].detach().cpu().tolist()
    return [f"{phase} | t={time_s:.2f} s | safe={float(task.safe_force_limit[0, 0]):.1f} N",
            f"World net force: [{force[0]:.1f}, {force[1]:.1f}, {force[2]:.1f}] N",
            f"Root velocity: [{velocity[0]:.3f}, {velocity[1]:.3f}] m/s | ref: [{target[0]:.3f}, {target[1]:.3f}]"]


def frame_count(duration, dt):
    return max(1, math.ceil(duration / dt - 1e-9))


def save_auxiliary_trace(path, times, targets, predictions):
    """Single-env, post-step samples. Undefined scores/delays remain null."""
    true, pred = np.asarray(targets), np.asarray(predictions)
    axes = ("fx_N", "fy_N", "fz_N", "vx_m_s", "vy_m_s", "over_safe")
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite auxiliary predictions")
    with Path(path).open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", *["true_" + k for k in axes], *["pred_" + k for k in axes]])
        for t, y, p in zip(times, true, pred):
            writer.writerow([t, *y, *p])
    rms = np.sqrt(np.mean((true[:, :5] - pred[:, :5]) ** 2, axis=0))
    actual, detected = true[:, 5] > .5, pred[:, 5] >= .5
    tp = int((actual & detected).sum())
    denom = int(actual.sum() + detected.sum())
    # A high prediction carried over from before onset is not a detection.
    rises = detected & ~np.r_[False, detected[:-1]]
    events = []
    for start in np.flatnonzero(actual & ~np.r_[False, actual[:-1]]):
        stop = start + 1
        while stop < len(times) and actual[stop]:
            stop += 1
        hits = np.flatnonzero(rises[start:stop])
        delay = times[start + hits[0]] - times[start] if len(hits) else None
        events.append(dict(first_positive_sample_s=times[start], delay_s=delay))
    return dict(rmse=dict(zip(axes, rms.tolist())), over_safe_f1=2 * tp / denom if denom else None,
                positives=int(actual.sum()), predicted_positives=int(detected.sum()), tp=tp, events=events)
