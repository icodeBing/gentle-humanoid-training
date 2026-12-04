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


def policy_input(obs, phase):
    # Never accidentally evaluate a teacher via the student estimator.
    if phase == "train":
        return {"policy": obs["policy"], "priv": obs["priv"]}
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
    def __init__(self, path):
        self.file = Path(path).open("w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=[
            "time_s", "body", "fx_N", "fy_N", "fz_N", "norm_N", "safe_N",
            "root_x_m", "root_y_m", "root_z_m", "vx_m_s", "vy_m_s",
            "ref_vx_m_s", "ref_vy_m_s", "reward", "terminated", "truncated",
        ])
        self.writer.writeheader()

    def write(self, time_s, task, robot, reference, reward, terminated, truncated):
        forces = task.force_applied_w[0].detach().cpu().numpy()
        position = robot.data.root_link_pos_w[0].detach().cpu().tolist()
        velocity = robot.data.root_link_lin_vel_w[0].detach().cpu().tolist()
        target = reference[0].detach().cpu().tolist()
        safe = float(task.safe_force_limit[0, 0])
        names = [robot.body_names[i] for i in task.force_apply_idx_asset.tolist()]
        for name, f in zip(names, forces):
            self.writer.writerow(dict(time_s=time_s, body=name, fx_N=float(f[0]), fy_N=float(f[1]),
                fz_N=float(f[2]), norm_N=float(np.linalg.norm(f)), safe_N=safe,
                root_x_m=position[0], root_y_m=position[1], root_z_m=position[2],
                vx_m_s=velocity[0], vy_m_s=velocity[1], ref_vx_m_s=target[0], ref_vy_m_s=target[1],
                reward=reward, terminated=terminated, truncated=truncated))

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
