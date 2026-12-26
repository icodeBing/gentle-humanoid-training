"""Replay native SETTLE mjlab checkpoints, with headless MP4, force and gait logs."""

import argparse
from copy import copy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, choices=(1,), default=1,
                        help="Single robot replay; no auto-reset after falling")
    parser.add_argument("--duration", type=float, default=20.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true", help="Record MP4 without requiring a display")
    parser.add_argument("--play", action="store_true", help="Also open a local MuJoCo window (requires DISPLAY)")
    parser.add_argument("--viser", action="store_true", help="Launch interactive Viser 3D web viewer for live inference")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--viser-host", default="127.0.0.1", help="Bind address for Viser server")
    parser.add_argument("--viser-port", type=int, default=8081, help="Port for Viser server")
    parser.add_argument("--show-force", action="store_true", help="Show physical force arrows and video HUD")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-sensor-noise", action="store_true")
    parser.add_argument("--settle-force-mode", choices=("random", "off", "stable", "spring", "pulse"), default="off")
    parser.add_argument("--settle-force-magnitude", type=float, default=10., help="N per selected body, for stable mode")
    parser.add_argument("--settle-force-direction", type=float, nargs=3, default=(1., 0., 0.),
                        help="World direction for stable; body direction for spring/pulse")
    parser.add_argument("--settle-force-bodies", nargs="+",
                        help="MJCF names; left/right_hand_mimic aliases accepted; default left hand (all for random)")
    parser.add_argument("--settle-safe-force", type=float, default=15.)
    parser.add_argument("--settle-force-start", type=float, default=2.)
    parser.add_argument("--settle-force-end", type=float)
    parser.add_argument("--settle-force-ramp", type=float, default=0.)
    parser.add_argument("--settle-spring-stiffness", type=float, default=100.)
    parser.add_argument("--settle-spring-offset", type=float, default=.2)
    parser.add_argument("--task", choices=("settle", "carry"),
                        help="Override replay task preset (defaults to checkpoint task or 'settle')")
    parser.add_argument("--carry-pose", choices=("default", "nominal", "low", "high", "narrow", "wide", "clamp", "cradle", "solo_under"),
                        help="Fix upper-body nominal pose preset during carry replay")
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    values = (args.duration, args.settle_force_magnitude, args.settle_safe_force,
              args.settle_force_start, args.settle_force_ramp, args.settle_spring_stiffness,
              args.settle_spring_offset, *args.settle_force_direction)
    if not all(math.isfinite(x) for x in values):
        parser.error("Replay values must be finite")
    if args.duration <= 0 or args.width < 320 or args.height < 240 or args.width % 2 or args.height % 2:
        parser.error("Duration must be positive; width/height must be even and at least 320x240")
    if not 5 <= args.settle_safe_force <= 15:
        parser.error("Safe force must be within 5..15 N")
    if min(args.settle_force_magnitude, args.settle_force_start, args.settle_force_ramp,
           args.settle_spring_stiffness, args.settle_spring_offset) < 0:
        parser.error("Force, times, stiffness and offset must be non-negative")
    if sum(x*x for x in args.settle_force_direction) < 1e-12:
        parser.error("Force direction must be nonzero")
    if args.settle_force_end is not None and (not math.isfinite(args.settle_force_end)
                                             or args.settle_force_end <= args.settle_force_start):
        parser.error("Force end must be finite and greater than force start")
    if args.settle_force_mode == "pulse" and args.settle_force_end is None:
        parser.error("Pulse requires --settle-force-end")
    if not 1 <= args.viser_port <= 65535:
        parser.error("Viser port must be within 1..65535")
    if args.viser and (args.play or args.video):
        parser.error("--viser cannot be combined with --play or --video")
    return args


def main(argv=None):
    args = parse_args(argv)
    # MuJoCo selects the GL backend on import. Headless video uses EGL by
    # mjlab's default; a native window needs GLFW instead.
    if args.play:
        os.environ["MUJOCO_GL"] = "glfw"
    import torch
    import yaml
    from mjlab.envs import ManagerBasedRlEnv
    from gentle_mjlab.env_cfg import make_env_cfg
    from gentle_mjlab.learning import SettleActor, runner_config
    from gentle_mjlab.gait_recording import GaitLog
    from gentle_mjlab.gait_reward import GaitFeet
    from gentle_mjlab.replay import (ReplayLog, VideoWriter, checkpoint_phase, configure_load,
                                    draw_forces, frame_count, hud_lines, policy_input, replay_gait_enabled, save_auxiliary_trace)
    from gentle_mjlab.task import task_config_path

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    # Validate schema/phase before allocating simulation/renderer resources.
    phase = checkpoint_phase(checkpoint, checkpoint.get("joint_names", []) if isinstance(checkpoint, dict) else [])
    variant = checkpoint.get("student_variant", "implicit")
    task_name = args.task or checkpoint.get("settle_task", "settle")
    torso = "torso_link" in (args.settle_force_bodies or [])
    if torso and (phase == "train" or args.settle_force_mode != "stable" or len(args.settle_force_bodies) != 1):
        raise ValueError("torso_link requires a student and a single-site stable load")
    saved_task = args.checkpoint.parent / "task.yaml"
    saved = yaml.safe_load(saved_task.read_text()) if saved_task.is_file() else None
    current = yaml.safe_load(task_config_path(task_name).read_text())
    # Before heading control was added, fixed heading was implicit. Only
    # accept the missing block as a whole, keeping all other config checks.
    heading_keys = {
        "heading_mode", "pure_axis_probability", "rc_yaw_rate_range",
        "rc_turn_in_place_probability", "rc_steer_while_pull_probability",
        "heading_turn_gain", "max_turn_yaw_rate", "backward_enter_deg",
        "backward_exit_deg", "turn_stepping_radius",
    }
    legacy = (args.viser and saved is not None and "command" in saved
              and heading_keys.isdisjoint(saved["command"]))
    if legacy:
        for key in heading_keys:
            current["command"].pop(key, None)
    gait_enabled = replay_gait_enabled(saved, current, checkpoint)

    cfg = make_env_cfg(num_envs=1, seed=args.seed, student_train=True, randomize=False,
                       gait_enabled=gait_enabled, student_variant=variant, torso_replay=torso,
                       task_name=task_name)
    if legacy:
        cfg.commands["settle"].legacy_heading = True
        print("[Viser] Legacy checkpoint: fixed heading")
    cfg.auto_reset = bool(args.viser)
    cfg.episode_length_s = 3600. if args.viser else max(30., args.duration + .02)
    cfg.viewer.width, cfg.viewer.height = args.width, args.height
    cfg.viewer.max_extra_envs = 0
    # AUTO is a free camera in mjlab 1.6.1: entity_name alone does not
    # enable tracking, so the old default looked at the ground origin.
    # Track the robot at body height and frame the full silhouette below HUD.
    cfg.viewer.origin_type = cfg.viewer.OriginType.ASSET_ROOT
    cfg.viewer.lookat = (0., 0., .8)
    # Verified against the G1 MJCF: 180 degrees shows face/chest/kneecaps;
    # 30 degrees observes the back of this model in MuJoCo's camera convention.
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 2.8, -20., 180.

    class ReplayEnv(ManagerBasedRlEnv):
        def update_visualizers(self, visualizer):
            if args.show_force or args.viser:
                draw_forces(visualizer, self.command_manager.get_term("settle").task, self.scene["robot"])

        def reset(self, *r_args, **r_kwargs):
            result = super().reset(*r_args, **r_kwargs)
            if args.viser:
                self.command_manager.get_term("settle").task.before_update()
                self.obs_buf = self.observation_manager.compute(update_history=True)
                return self.obs_buf, result[1]
            return result

        def get_observations(self):
            return self.obs_buf

    if args.viser:
        _run_viser(args, cfg, ReplayEnv, checkpoint, phase,
                   SettleActor, runner_config, checkpoint_phase, configure_load, policy_input)
        return

    output = args.output_dir or Path("outputs/mjlab/replay") / f"{datetime.now():%Y%m%d_%H%M%S_%f}-{phase}"
    output.mkdir(parents=True, exist_ok=True)
    # Never silently replace a previous recording/log in an explicit directory.
    for filename in ("auxiliary.csv", "forces.csv", "gait.csv", "gait.json", "replay.mp4", "summary.json", "args.json"):
        if (output / filename).exists():
            raise FileExistsError(f"Replay output already exists: {output / filename}; choose a new --output-dir")
    (output / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))
    env = ReplayEnv(cfg, device=args.device, render_mode="rgb_array" if args.video else None)
    video = log = gait = window = None
    steps = 0
    terminated = truncated = False
    reward_sum = 0.
    times, targets, predictions = [], [], []
    stop_reason = "duration"
    try:
        robot = env.scene["robot"]
        checkpoint_phase(checkpoint, robot.joint_names)
        term = env.command_manager.get_term("settle")
        c = term.task
        if args.carry_pose is not None:
            c.set_eval_carry_pose(args.carry_pose)
        names = configure_load(c, args)
        term.proprio.noise_enabled = not args.no_sensor_noise
        env.reset()
        c.before_update()  # Prepare interval zero using the evaluation schedule.
        # get_observations() would return the manager's cached reset frame.
        # Recompute after changing references; our histories live in Proprioception
        # and are not advanced by observation-manager computation.
        obs = env.observation_manager.compute(update_history=True)
        model_cfg = runner_config(phase, student_variant=variant)["actor"]
        for key in ("class_name", "cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            model_cfg.pop(key, None)
        actor = SettleActor(obs, {"actor": ("policy", "priv")}, "actor",
                            env.action_manager.total_action_dim, **model_cfg).to(args.device).eval()
        actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
        print(f"[Replay] phase={phase} ({'teacher' if phase == 'train' else 'student'}), bodies={names}")
        print(f"[Replay] output={output.resolve()}; stop at first fall; action sampling disabled")
        log = ReplayLog(output / "forces.csv")
        gait_feet = env.reward_manager.get_term_cfg("gait").func.feet if gait_enabled else GaitFeet(env)
        gait = GaitLog(output / "gait.csv", env, feet=gait_feet, source=dict(
            phase=phase, checkpoint=str(args.checkpoint.resolve()), seed=args.seed))
        if args.video:
            video = VideoWriter(output / "replay.mp4", args.width, args.height, 1. / env.step_dt)
        if args.play:
            import mujoco
            import mujoco.viewer
            native_model = copy(env.sim.mj_model)
            native_data = mujoco.MjData(native_model)
            window = mujoco.viewer.launch_passive(native_model, native_data)
            window.cam.distance, window.cam.elevation, window.cam.azimuth = (
                cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth)
        with torch.inference_mode():
            for step in range(frame_count(args.duration, env.step_dt)):
                started = time.monotonic()
                reference = c.root_vel_ref_w.clone()
                reference_state = log.capture(c)
                action = actor(policy_input(obs, phase, variant), stochastic_output=False)
                gait.begin_step()
                obs, reward, terminations, timeouts, _ = env.step(action)
                if not all(torch.isfinite(v).all() for v in obs.values()) or not torch.isfinite(reward).all():
                    raise FloatingPointError("Non-finite replay observations/reward")
                terminated, truncated = bool(terminations[0]), bool(timeouts[0])
                steps = step + 1
                elapsed = steps * env.step_dt
                if variant == "aux":
                    times.append(elapsed)
                    targets.append(obs["aux_target"][0].tolist())
                    predictions.append(actor.predict_aux(obs["policy"])[0].tolist())
                reward_sum += float(reward[0])
                log.write(elapsed, c, robot, reference, float(reward[0]), terminated, truncated, reference_state)
                gait.write(step, terminated, truncated)
                if video:
                    frame = env.render()
                    text = hud_lines(elapsed, phase, c, robot, reference) if args.show_force else None
                    video.write(frame, text)
                if window:
                    from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer
                    with window.lock():
                        native_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                        native_data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
                        mujoco.mj_forward(native_model, native_data)
                        window.cam.lookat[:] = robot.data.root_link_pos_w[0].cpu().numpy()
                        window.user_scn.ngeom = 0
                        if args.show_force:
                            draw_forces(MujocoNativeDebugVisualizer(window.user_scn, native_model, env_idx=0), c, robot)
                    window.sync()
                    if not window.is_running():
                        stop_reason = "window_closed"
                        break
                    time.sleep(max(0., env.step_dt - (time.monotonic() - started)))
                if terminated or truncated:
                    stop_reason = "fall" if terminated else "timeout"
                    print(f"[Replay] stopped at {elapsed:.2f} s: {stop_reason}")
                    break
    finally:
        if window:
            window.close()
        if video:
            video.close()
        if log:
            log.close()
        if gait:
            gait.close()
        env.close()
    summary = dict(phase=phase, student_variant=variant, checkpoint=str(args.checkpoint.resolve()), steps=steps,
        duration_s=steps * env.step_dt, stop_reason=stop_reason, terminated=terminated,
        truncated=truncated, reward_sum=reward_sum, seed=args.seed,
        video_frames=video.frames if video else 0, gait_rows=gait.rows if gait else 0)
    if times:
        summary["auxiliary"] = save_auxiliary_trace(output / "auxiliary.csv", times, targets, predictions)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if video:
        print(f"Video: {(output / 'replay.mp4').resolve()}")
    print(f"Force log: {(output / 'forces.csv').resolve()}")
    print(f"Gait log: {(output / 'gait.csv').resolve()}")


def _run_viser(args, cfg, env_cls, checkpoint, phase,
               actor_cls, runner_config, checkpoint_phase, configure_load, policy_input):
    import numpy as np
    import torch
    import viser
    from mjlab.viewer import ViserPlayViewer

    variant = checkpoint.get("student_variant", "implicit")
    env = env_cls(cfg, device=args.device, render_mode=None)
    server = None
    try:
        robot = env.scene["robot"]
        checkpoint_phase(checkpoint, robot.joint_names)
        term = env.command_manager.get_term("settle")
        task = term.task
        if args.carry_pose is not None:
            task.set_eval_carry_pose(args.carry_pose)
        elif getattr(task, "carry_pose_enabled", False):
            task.set_eval_carry_pose("nominal")
        # Default to interactive constant-force mode when launched with --viser and mode=off.
        if args.settle_force_mode == "off":
            args.settle_force_mode = "stable"
            args.settle_force_magnitude = 0.
            args.settle_force_start = 0.
            args.settle_force_end = None
            args.settle_force_ramp = 0.
        names = configure_load(task, args)
        term.proprio.noise_enabled = not args.no_sensor_noise
        obs, _ = env.reset()
        model_cfg = runner_config(phase, student_variant=variant)["actor"]
        for key in ("class_name", "cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            model_cfg.pop(key, None)
        actor = actor_cls(obs, {"actor": ("policy", "priv")}, "actor",
                          env.action_manager.total_action_dim, **model_cfg).to(args.device).eval()
        actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)

        import mujoco
        fk_model = copy(env.sim.mj_model)
        fk_data = mujoco.MjData(fk_model)
        fk_qpos_adrs = [
            int(fk_model.jnt_qposadr[mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in robot.joint_names
        ]
        fk_pelvis_id = mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        fk_force_body_ids = [
            mujoco.mj_name2id(fk_model, mujoco.mjtObj.mjOBJ_BODY, robot.body_names[int(i)])
            for i in task.force_apply_idx_asset.tolist()
        ]
        wrist_j_ids, _ = robot.find_joints(r".*_wrist_.*")
        shoulder_j_ids, _ = robot.find_joints(r".*(shoulder|elbow).*")

        def _compute_nominal_hand_b_for_pose(target_q_1d):
            fk_data.qpos[:] = 0.0
            fk_data.qpos[2] = 0.78
            fk_data.qpos[3] = 1.0
            q_np = target_q_1d.detach().cpu().numpy()
            for adr, val in zip(fk_qpos_adrs, q_np):
                fk_data.qpos[adr] = float(val)
            mujoco.mj_forward(fk_model, fk_data)
            pelvis_pos = fk_data.xpos[fk_pelvis_id]
            rel = np.stack([fk_data.xpos[bid] - pelvis_pos for bid in fk_force_body_ids], axis=0)
            return torch.tensor(rel, dtype=torch.float32, device=task.device)

        server = viser.ViserServer(host=args.viser_host, port=args.viser_port, label="G1 SETTLE")
        drag_handle = server.scene.add_transform_controls(
            "/settle/drag_handle", scale=0.25, disable_rotations=True,
            depth_test=False, visible=False,
        )
        drag_state = {"enabled": False}

        def _selected_body_pos_w():
            mask = task.eval_force_body_mask
            asset_ids = task.force_apply_idx_asset[mask]
            if asset_ids.numel() == 0:
                asset_ids = task.force_apply_idx_asset[:1]
            return robot.data.body_com_pos_w[0, asset_ids].mean(dim=0).detach().cpu().numpy()

        def _snap_handle():
            pos = _selected_body_pos_w()
            drag_handle.position = (float(pos[0]), float(pos[1]), float(pos[2]))

        telemetry_state = {"step": 0, "infer_ms": 0.0}
        heading_state = {"target_active": False, "target_rad": 0.0}

        def _body_yaw_rad():
            fwd = task._current_forward_w()[0].detach().cpu().tolist()
            return math.atan2(fwd[1], fwd[0])

        def policy(current_obs):
            if heading_state["target_active"] and getattr(task, "heading_mode", "fixed") == "follow_pull":
                cur_yaw = _body_yaw_rad()
                err = math.atan2(
                    math.sin(heading_state["target_rad"] - cur_yaw),
                    math.cos(heading_state["target_rad"] - cur_yaw),
                )
                if abs(err) < math.radians(3.0):
                    heading_state["target_active"] = False
                    task.eval_rc_yaw_rate = 0.0
                    rc_yaw_slider.value = 0.0
                else:
                    gain = float(getattr(task, "heading_turn_gain", 1.0))
                    max_wz = float(getattr(task, "max_turn_yaw_rate", 0.8))
                    task.eval_rc_yaw_rate = max(-max_wz, min(max_wz, gain * err))
            if drag_state["enabled"]:
                body_pos = _selected_body_pos_w()
                handle_pos = np.asarray(drag_handle.position, dtype=np.float64)
                delta = handle_pos - body_pos
                stiffness = float(stiffness_slider.value)
                force_vec = delta * stiffness
                mag = float(np.linalg.norm(force_vec))
                if mag > 1e-4:
                    capped = min(mag, 40.0)
                    direction = (force_vec / mag).tolist()
                    task.set_eval_stable_force(capped, direction)
                    task.set_eval_force_schedule("stable", start_s=0.0, end_s=None, ramp_s=0.0)
                else:
                    task.set_eval_stable_force(0.0, [1.0, 0.0, 0.0])
                    task.set_eval_force_schedule("stable", start_s=0.0, end_s=None, ramp_s=0.0)
            t0 = time.perf_counter()
            with torch.inference_mode():
                action = actor(policy_input(current_obs, phase, variant), stochastic_output=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            telemetry_state["infer_ms"] = (
                dt_ms if telemetry_state["step"] == 0
                else 0.85 * telemetry_state["infer_ms"] + 0.15 * dt_ms
            )
            telemetry_state["step"] += 1
            if telemetry_state["step"] % 5 == 0:
                vel = robot.data.root_link_lin_vel_w[0, :2].detach().cpu().tolist()
                ref = task.root_vel_ref_w[0, :2].detach().cpu().tolist()
                net_f = task.force_applied_w[0].sum(0).detach().cpu().tolist()
                v_norm = math.hypot(vel[0], vel[1])
                r_norm = math.hypot(ref[0], ref[1])
                f_norm = math.sqrt(net_f[0] ** 2 + net_f[1] ** 2 + net_f[2] ** 2)
                ms = telemetry_state["infer_ms"]
                hz = 1000.0 / max(ms, 1e-3)
                body_yaw_deg = math.degrees(_body_yaw_rad())
                rc_wz = float(task.eval_rc_yaw_rate or 0.0)
                h_mode = getattr(task, "heading_mode", "fixed")
                pelvis_z = float(robot.data.root_link_pos_w[0, 2])
                ref_z = float(task.root_height_ref[0, 0])
                base_z = float(getattr(task, "base_root_height_ref", task.root_height_ref)[0, 0])
                drop_cm = max(0.0, (base_z - ref_z) * 100.0)
                qfrc = robot.data.qfrc_actuator[0].abs().detach().cpu()
                w_max = float(qfrc[wrist_j_ids].max()) if wrist_j_ids else 0.0
                s_max = float(qfrc[shoulder_j_ids].max()) if shoulder_j_ids else 0.0
                vert_n = float(getattr(task, "eval_carry_vertical_n", 0.0))
                opp_n = float(getattr(task, "eval_carry_opposing_n", 0.0))
                pose_lbl = getattr(task, "eval_carry_pose", None) or ("carry" if getattr(task, "carry_pose_enabled", False) else "default")
                li, ri = getattr(task, "left_hand_force_idx", None), getattr(task, "right_hand_force_idx", None)
                if li is not None and ri is not None:
                    cur_hb = task._current_hand_b()[0]
                    hand_sag_cm = float(((task.nominal_hand_b[0, li, 2] - cur_hb[li, 2]) + (task.nominal_hand_b[0, ri, 2] - cur_hb[ri, 2])) * 50.0)
                else:
                    hand_sag_cm = 0.0
                telemetry_html.content = (
                    '<div style="font-size:0.85em;line-height:1.45;font-family:monospace;'
                    'padding:4px 8px;background:rgba(0,0,0,0.05);border-radius:4px;">'
                    f'<b>Root Vel:</b> [{vel[0]:+.3f}, {vel[1]:+.3f}] |v|={v_norm:.3f} m/s<br/>'
                    f'<b>Ref  Vel:</b> [{ref[0]:+.3f}, {ref[1]:+.3f}] |v|={r_norm:.3f} m/s<br/>'
                    f'<b>Pelvis Z:</b> {pelvis_z:.3f} m (ref={ref_z:.3f} m, drop={drop_cm:.1f} cm)<br/>'
                    f'<b>Hand Sag:</b> {hand_sag_cm:+.1f} cm | W={w_max:.1f}/5 ({w_max/5.0*100:.0f}%) S/E={s_max:.1f}/25 ({s_max/25.0*100:.0f}%)<br/>'
                    f'<b>Body Yaw:</b> {body_yaw_deg:+.1f} deg | RC wz: {rc_wz:+.2f} rad/s ({h_mode})<br/>'
                    f'<b>Net Force:</b> {f_norm:.1f} N (safe={float(task.safe_force_limit[0, 0]):.1f} N)<br/>'
                    f'<b>Carry   :</b> pose={pose_lbl} | Box={vert_n:.0f}N | Clamp=±{opp_n:.1f}N/h<br/>'
                    f'<b>Inference:</b> {ms:.2f} ms ({hz:.0f} Hz)'
                    '</div>'
                )
            return action

        init_dir = args.settle_force_direction
        init_xy = math.hypot(init_dir[0], init_dir[1])
        init_yaw = math.degrees(math.atan2(init_dir[1], init_dir[0])) if init_xy > 1e-6 else 0.
        init_pitch = math.degrees(math.atan2(init_dir[2], init_xy)) if (init_xy > 1e-6 or init_dir[2]) else 0.
        body_map = {
            "left_hand": ["left_wrist_yaw_link"],
            "right_hand": ["right_wrist_yaw_link"],
            "both_hands": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
            "left_wrist": ["left_wrist_roll_link"],
            "right_wrist": ["right_wrist_roll_link"],
            "both_wrists": ["left_wrist_roll_link", "right_wrist_roll_link"],
            "left_shoulder": ["left_shoulder_yaw_link"],
            "right_shoulder": ["right_shoulder_yaw_link"],
            "both_shoulders": ["left_shoulder_yaw_link", "right_shoulder_yaw_link"],
            "all_upper": [
                "left_shoulder_yaw_link", "right_shoulder_yaw_link",
                "left_wrist_roll_link", "right_wrist_roll_link",
                "left_wrist_yaw_link", "right_wrist_yaw_link",
            ],
        }
        init_body = next((k for k, v in body_map.items() if names and set(names) == set(v)), "left_hand")

        init_mode = "spring" if args.settle_force_mode in {"spring", "pulse"} else "stable"
        with server.gui.add_folder("SETTLE Interactive Force"):
            telemetry_html = server.gui.add_html(
                '<div style="font-size:0.85em;line-height:1.45;font-family:monospace;'
                'padding:4px 8px;background:rgba(0,0,0,0.05);border-radius:4px;">'
                '<b>Root Vel:</b> waiting...<br/>'
                '<b>Ref  Vel:</b> waiting...<br/>'
                '<b>Net Force:</b> 0.0 N<br/>'
                '<b>Inference:</b> -- ms (-- Hz)'
                '</div>'
            )
            drag_checkbox = server.gui.add_checkbox("3D Mouse Drag (Grab Gizmo)", initial_value=False)
            snap_button = server.gui.add_button("Snap / Release Handle")
            mode_select = server.gui.add_dropdown(
                "Load Mode", options=("stable", "spring"), initial_value=init_mode,
            )
            mag_slider = server.gui.add_slider(
                "Force (N / hand)", min=0.0, max=40.0, step=0.5,
                initial_value=float(args.settle_force_magnitude if init_mode == "stable" else 0.0),
            )
            stiffness_slider = server.gui.add_slider(
                "Spring Stiffness (N/m)", min=0.0, max=250.0, step=5.0,
                initial_value=float(args.settle_spring_stiffness),
            )
            offset_slider = server.gui.add_slider(
                "Spring Offset (m)", min=0.0, max=0.30, step=0.01,
                initial_value=float(args.settle_spring_offset),
            )
            yaw_slider = server.gui.add_slider(
                "Direction Yaw (deg)", min=-180.0, max=180.0, step=5.0,
                initial_value=float(round(init_yaw / 5.0) * 5.0),
            )
            pitch_slider = server.gui.add_slider(
                "Direction Pitch Up/Down (deg)", min=-90.0, max=90.0, step=5.0,
                initial_value=float(round(init_pitch / 5.0) * 5.0),
            )
            safe_slider = server.gui.add_slider(
                "Safe Threshold (N)", min=5.0, max=15.0, step=0.5,
                initial_value=float(args.settle_safe_force),
            )
            body_select = server.gui.add_dropdown(
                "Force Body", options=tuple(body_map.keys()), initial_value=init_body,
            )
            preset_buttons = server.gui.add_button_group(
                "Quick Force", options=("0 N", "+X 10N", "+X 25N", "-X 25N", "+Y 25N", "+Z 15N", "-Z 15N", "Spring 100"),
            )
        with server.gui.add_folder("Self-Rotation / Heading"):
            rc_yaw_slider = server.gui.add_slider(
                "RC Yaw Rate (rad/s)", min=-0.8, max=0.8, step=0.05,
                initial_value=float(getattr(task, "eval_rc_yaw_rate", None) or 0.0),
            )
            heading_slider = server.gui.add_slider(
                "Target Heading (deg)", min=-180.0, max=180.0, step=5.0,
                initial_value=0.0,
            )
            turn_buttons = server.gui.add_button_group(
                "Quick Turn", options=("Turn Left", "Stop Turn", "Turn Right", "Zero Heading"),
            )
        init_carry_pose = getattr(task, "eval_carry_pose", None) or ("nominal" if getattr(task, "carry_pose_enabled", False) else "default")
        with server.gui.add_folder("Carry Box Test (Pose / Weight / Clamp)"):
            carry_pose_select = server.gui.add_dropdown(
                "Carry Pose",
                options=("default", "nominal", "cradle", "clamp", "narrow", "wide", "low", "high", "solo_under"),
                initial_value=init_carry_pose,
            )
            box_weight_slider = server.gui.add_number(
                "Box Weight -Z (N total)", initial_value=0.0, min=0.0, step=5.0,
            )
            clamp_force_slider = server.gui.add_slider(
                "Bilateral Clamp ±Y (N/hand)", min=0.0, max=25.0, step=0.5, initial_value=0.0,
            )
            carry_buttons = server.gui.add_button_group(
                "Quick Carry",
                options=("Unload", "Box 30N", "Box 60N", "Box 100N", "Clamp 10N", "Box40+Pull20"),
            )

        def _apply_gui_force(*_):
            safe = float(safe_slider.value)
            bodies = body_map[body_select.value]
            if drag_state["enabled"]:
                task.set_eval_spring(safe_force=safe, body_names=bodies)
                task.safe_force_limit[:] = safe
                return
            yaw_rad = math.radians(float(yaw_slider.value))
            pitch_rad = math.radians(float(pitch_slider.value))
            cp = math.cos(pitch_rad)
            direction = [cp * math.cos(yaw_rad), cp * math.sin(yaw_rad), math.sin(pitch_rad)]
            mode = mode_select.value
            stiffness = float(stiffness_slider.value)
            offset = float(offset_slider.value)
            task.set_eval_spring(
                stiffness=stiffness if mode == "spring" else None,
                offset=offset if mode == "spring" else None,
                direction=direction if mode == "spring" else None,
                safe_force=safe,
                body_names=bodies,
            )
            task.safe_force_limit[:] = safe
            if mode == "spring":
                dir_t = torch.tensor(direction, dtype=torch.float32, device=task.device).reshape(1, 1, 3)
                task.force_dir_b[:] = dir_t.expand(-1, task.num_force_bodies, -1)
                task.force_offset[:] = offset
                task.force_origin_b[:] = task.nominal_hand_b + task.force_dir_b * task.force_offset
                task.force_kp_nominal[:] = stiffness * task.eval_force_body_mask.reshape(1, -1, 1)
                task.set_eval_force_schedule("spring", start_s=0.0, end_s=None, ramp_s=0.0)
            else:
                task.set_eval_stable_force(float(mag_slider.value), direction)
                task.set_eval_force_schedule("stable", start_s=0.0, end_s=None, ramp_s=0.0)

        @drag_checkbox.on_update
        def _(_):
            drag_state["enabled"] = bool(drag_checkbox.value)
            if drag_state["enabled"]:
                task.set_eval_spring(safe_force=float(safe_slider.value), body_names=body_map[body_select.value])
                task.safe_force_limit[:] = float(safe_slider.value)
                _snap_handle()
                drag_handle.visible = True
            else:
                drag_handle.visible = False
                task.set_eval_stable_force(0.0, [1.0, 0.0, 0.0])
                task.set_eval_force_schedule("stable", start_s=0.0, end_s=None, ramp_s=0.0)

        @snap_button.on_click
        def _(_):
            if drag_state["enabled"]:
                _snap_handle()

        @body_select.on_update
        def _(_):
            _apply_gui_force()
            if drag_state["enabled"]:
                _snap_handle()

        for ctrl in (mode_select, mag_slider, stiffness_slider, offset_slider, yaw_slider, pitch_slider, safe_slider):
            ctrl.on_update(_apply_gui_force)

        @preset_buttons.on_click
        def _(event):
            if drag_state["enabled"]:
                drag_checkbox.value = False
                drag_state["enabled"] = False
                drag_handle.visible = False
            if event.target.value == "Spring 100":
                mode_select.value = "spring"
                stiffness_slider.value = 100.0
                offset_slider.value = 0.20
                yaw_slider.value = 0.0
                pitch_slider.value = 0.0
                _apply_gui_force()
                return
            presets = {
                "0 N": (0.0, yaw_slider.value, pitch_slider.value),
                "+X 10N": (10.0, 0.0, 0.0),
                "+X 25N": (25.0, 0.0, 0.0),
                "-X 25N": (25.0, 180.0, 0.0),
                "+Y 25N": (25.0, 90.0, 0.0),
                "+Z 15N": (15.0, 0.0, 90.0),
                "-Z 15N": (15.0, 0.0, -90.0),
            }
            mode_select.value = "stable"
            mag, yaw, pitch = presets[event.target.value]
            mag_slider.value = mag
            yaw_slider.value = yaw
            pitch_slider.value = pitch
            _apply_gui_force()

        def _apply_target_heading(deg):
            rad = math.radians(float(deg))
            heading_state["target_rad"] = rad
            vec = torch.tensor([[math.cos(rad), math.sin(rad), 0.0]], dtype=torch.float32, device=task.device)
            task.heading_ref_w[:] = vec
            if getattr(task, "heading_mode", "fixed") == "follow_pull":
                heading_state["target_active"] = True
            else:
                heading_state["target_active"] = False
                if hasattr(task, "hold_heading_w"):
                    task.hold_heading_w[:] = vec

        @rc_yaw_slider.on_update
        def _(_):
            heading_state["target_active"] = False
            task.eval_rc_yaw_rate = float(rc_yaw_slider.value)

        @heading_slider.on_update
        def _(_):
            _apply_target_heading(heading_slider.value)

        @turn_buttons.on_click
        def _(event):
            choice = event.target.value
            if choice == "Turn Left":
                heading_state["target_active"] = False
                if getattr(task, "heading_mode", "fixed") == "follow_pull":
                    rc_yaw_slider.value = 0.6
                    task.eval_rc_yaw_rate = 0.6
                else:
                    new_deg = ((float(heading_slider.value) + 30.0 + 180.0) % 360.0) - 180.0
                    heading_slider.value = new_deg
                    _apply_target_heading(new_deg)
            elif choice == "Turn Right":
                heading_state["target_active"] = False
                if getattr(task, "heading_mode", "fixed") == "follow_pull":
                    rc_yaw_slider.value = -0.6
                    task.eval_rc_yaw_rate = -0.6
                else:
                    new_deg = ((float(heading_slider.value) - 30.0 + 180.0) % 360.0) - 180.0
                    heading_slider.value = new_deg
                    _apply_target_heading(new_deg)
            elif choice == "Stop Turn":
                heading_state["target_active"] = False
                rc_yaw_slider.value = 0.0
                task.eval_rc_yaw_rate = 0.0
            elif choice == "Zero Heading":
                rc_yaw_slider.value = 0.0
                task.eval_rc_yaw_rate = 0.0
                heading_slider.value = 0.0
                _apply_target_heading(0.0)

        def _apply_carry_pose(*_):
            preset = carry_pose_select.value
            task.set_eval_carry_pose(preset)
            prev_enabled = getattr(task, "carry_pose_enabled", False)
            task.carry_pose_enabled = True
            task.sample_target_pose(torch.tensor([0], dtype=torch.long, device=task.device))
            task.carry_pose_enabled = prev_enabled
            new_nom = _compute_nominal_hand_b_for_pose(task.target_joint_pos[0])
            task.nominal_hand_b[0] = new_nom
            task.force_origin_b[0] = task.nominal_hand_b[0] + task.force_dir_b[0] * task.force_offset[0]

        def _apply_carry_loads(*_):
            task.set_eval_carry_loads(
                vertical_n=float(box_weight_slider.value),
                opposing_n=float(clamp_force_slider.value),
            )

        carry_pose_select.on_update(_apply_carry_pose)
        box_weight_slider.on_update(_apply_carry_loads)
        clamp_force_slider.on_update(_apply_carry_loads)

        @carry_buttons.on_click
        def _(event):
            choice = event.target.value
            if drag_state["enabled"]:
                drag_checkbox.value = False
                drag_state["enabled"] = False
                drag_handle.visible = False
            if choice == "Unload":
                box_weight_slider.value = 0.0
                clamp_force_slider.value = 0.0
                mag_slider.value = 0.0
                _apply_carry_loads()
                _apply_gui_force()
            elif choice == "Box 30N":
                box_weight_slider.value = 30.0
                clamp_force_slider.value = 0.0
                _apply_carry_loads()
            elif choice == "Box 60N":
                box_weight_slider.value = 60.0
                clamp_force_slider.value = 0.0
                _apply_carry_loads()
            elif choice == "Box 100N":
                box_weight_slider.value = 100.0
                clamp_force_slider.value = 0.0
                _apply_carry_loads()
            elif choice == "Clamp 10N":
                box_weight_slider.value = 0.0
                clamp_force_slider.value = 10.0
                _apply_carry_loads()
            elif choice == "Box40+Pull20":
                box_weight_slider.value = 40.0
                clamp_force_slider.value = 0.0
                _apply_carry_loads()
                mode_select.value = "stable"
                body_select.value = "both_hands"
                mag_slider.value = 10.0  # 10 N/hand * 2 hands = 20 N total +X pull
                yaw_slider.value = 0.0
                pitch_slider.value = 0.0
                _apply_gui_force()

        print(f"[Viser] phase={phase} ({'teacher' if phase == 'train' else 'student'}), checkpoint={args.checkpoint}")
        port = server.get_port()
        url = f"http://{args.viser_host}:{port}/"
        print(f"[Viser] server listening on {url}", flush=True)
        if args.open_browser:
            import webbrowser
            webbrowser.open_new_tab(url)
        else:
            print(f"[Viser] local tunnel: ssh -N -L 127.0.0.1:18081:127.0.0.1:{port} zjutrobot706")
            print("[Viser] then open http://127.0.0.1:18081 in your browser (Ctrl+C to stop)")
        viewer = ViserPlayViewer(env, policy, frame_rate=1. / env.step_dt, viser_server=server)
        viewer.run()
    finally:
        if server is not None:
            server.stop()
        env.close()


if __name__ == "__main__":
    main()
