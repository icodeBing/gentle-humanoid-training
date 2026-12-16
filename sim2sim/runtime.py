"""CPU closed-loop MuJoCo runner for exported Isaac SETTLE students."""
import argparse
import copy
import itertools
import queue
import csv
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from .build_asset import build_asset, DEFAULT_CONFIG
from .control import ActionProcessor, Proprioception, envelope
from .interaction import ConstantForce
from .trajectory import RootTrajectory


class Simulation:
    def __init__(self, export_dir, config=DEFAULT_CONFIG, xml=None, dt=None, seed=0,
                 safe=15., noise=False, randomize_action=False, delay=None):
        self.export_dir = Path(export_dir).expanduser().resolve()
        self.meta = json.loads((self.export_dir / 'policy.json').read_text())
        self.cfg = yaml.safe_load(Path(config).read_text())
        meta = self.meta
        if meta.get('root_velocity_point', 'com') not in ('link', 'com'):
            raise ValueError('Unknown exported root velocity reference point')
        if meta.get('phase') not in ('adapt', 'finetune') or meta.get('in_keys') != ['policy']:
            raise ValueError('This profile requires a proprioceptive adapt/finetune student, not a teacher')
        if not meta.get('normalization_included') or not meta.get('deterministic'):
            raise ValueError('Expected exported normalization and deterministic action means')
        if self.cfg['schema'] != 'isaac_settle_v3':
            raise ValueError('Unsupported controller profile; mjlab requires verified profile metadata')
        self.xml = Path(xml) if xml else build_asset(config=config)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.control_dt = float(meta['control_dt'])
        self.dt = float(dt or meta['isaac_physics_dt'])
        if not np.isclose(self.dt, float(meta['isaac_physics_dt'])):
            raise ValueError('This observation/action profile preserves the training physics dt; changing it requires resampling the substep filters and delays')
        self.decimation = int(round(self.control_dt / self.dt))
        if self.dt <= 0 or self.decimation < 2 or not np.isclose(self.decimation * self.dt, self.control_dt):
            raise ValueError('Control period must be an integer multiple of physics dt (at least two substeps)')
        self.model.opt.timestep = self.dt
        self.model.vis.global_.offwidth = 960
        self.model.vis.global_.offheight = 720
        self.data = mujoco.MjData(self.model)
        self.joints = [self.model.joint(name).id for name in meta['joint_names']]
        if len(set(self.joints)) != 29 or self.model.nu != 29 or self.model.nq != 36:
            raise ValueError('Expected a free-base 29-joint G1 model without extra movable joints')
        self.qids = self.model.jnt_qposadr[self.joints]
        self.vids = self.model.jnt_dofadr[self.joints]
        self.aids = np.array([self.model.actuator(name).id for name in meta['joint_names']])
        for j, a in zip(self.joints, self.aids):
            if self.model.actuator_trnid[a, 0] != j:
                raise ValueError('Actuator/joint name mapping disagrees')
        self.root = self.model.body('pelvis').id
        self.feet = [self.model.body(n + '_ankle_roll_link').id for n in ('left', 'right')]
        self.safe = safe
        self.rc_yaw_rate = 0.0
        self.seed, self.noise = seed, noise
        self.randomize_action, self.fixed_delay = randomize_action, delay
        self.inference_times = []
        self.reset()
        measured = self.obs.observation(self.rotation, self.action.buffer, self.safe)
        if measured.shape != self.current_obs.shape:
            raise ValueError(f'Observation assembly shape {measured.shape} differs from exported shape {self.current_obs.shape}')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.export_dir / 'policy.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
        ins, outs = self.session.get_inputs(), self.session.get_outputs()
        if len(ins) != 1 or ins[0].name != 'policy' or ins[0].type != 'tensor(float)' or ins[0].shape[-1] != measured.shape[-1]:
            raise ValueError('ONNX input does not match the metadata')
        if len(outs) != 1 or outs[0].name != 'action' or outs[0].shape[-1] != 29:
            raise ValueError('ONNX must return one 29-dimensional action tensor')
        self.constant_force = None
        self.interaction_bodies = [n for n in ('left_shoulder_yaw_link', 'right_shoulder_yaw_link',
                                              'left_wrist_roll_link', 'right_wrist_roll_link',
                                              'left_hand_mimic', 'right_hand_mimic')]

    def reset(self):
        """Reset simulator, policy histories and filters without replacing m/d."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = [0, 0, self.cfg['root_height'], 1, 0, 0, 0]
        self.data.qpos[self.qids] = self.meta['default_joint_pos']
        self.data.ctrl[self.aids] = self.meta['default_joint_pos']
        mujoco.mj_forward(self.model, self.data)
        self.trajectory = RootTrajectory(self.data.xpos[self.root])
        self.action = ActionProcessor(self.meta, self.cfg, self.decimation, self.seed,
                                      self.randomize_action, self.fixed_delay)
        self.obs = Proprioception(self.meta, self.q, self.rotation, self.noise, self.seed)
        self.current_obs = np.zeros((1, self.meta['in_shapes'][0][-1]), dtype=np.float32)
        self.reference_velocity = np.zeros(3)
        self.last_mouse_wrench = np.zeros_like(self.data.xfrc_applied)
        self.last_perturb = None
        self.last_constant_force = np.zeros(3)
        if getattr(self, "constant_force", None) is not None:
            self.constant_force.active = False

    def apply_external_wrenches(self, load, time, perturb=None):
        """Recompute mouse spring/damping at EVERY physics substep.

        Viewer.sync() writes mouse forces, but the scripted-load clearing used
        to erase them before mj_step. Reapply the perturbation snapshot first;
        then ADD scripted loads because mjv_applyPerturbForce overwrites the
        selected body's wrench. No pose editing/teleporting is used.
        """
        self.data.xfrc_applied[:] = 0
        if perturb is not None and not (getattr(self, 'constant_force', None) and self.constant_force.active):
            mujoco.mjv_applyPerturbForce(self.model, self.data, perturb)
        self.last_mouse_wrench[:] = self.data.xfrc_applied
        scripted = load.forces(self, time)
        for body, force in scripted.items():
            self.data.xfrc_applied[self.model.body(body).id, :3] += force
        self.last_constant_force[:] = 0
        if self.constant_force is not None:
            self.constant_force.apply(self.model, self.data)
            self.last_constant_force[:] = self.constant_force.force
        return scripted

    @property
    def q(self):
        return self.data.qpos[self.qids].copy()

    @property
    def rotation(self):
        return self.data.xmat[self.root].reshape(3, 3).copy()

    def velocity(self):
        # Isaac Lab 2.2 root_lin_vel_w is root *COM* velocity, not link-origin
        # velocity. MuJoCo free-joint translation velocity is at the link origin.
        rotation = self.rotation
        angular = rotation @ self.data.qvel[3:6]
        linear = self.data.qvel[:3].copy()
        if self.meta.get('root_velocity_point', 'com') == 'com':
            linear += np.cross(angular, self.data.xipos[self.root] - self.data.xpos[self.root])
        return linear.copy(), angular.copy()

    def foot_contact(self):
        forces = np.zeros((2, 3))
        slip = np.zeros(2)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[[c.geom1, c.geom2]]
            for k, body in enumerate(self.feet):
                if body in (b1, b2) and 0 in (b1, b2):
                    local = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, i, local)
                    force = c.frame.reshape(3, 3).T @ local[:3]
                    forces[k] += force if b2 == body else -force
                    velocity = np.zeros(6)
                    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
                    at_contact = velocity[3:] + np.cross(velocity[:3], c.pos - self.data.xipos[body])
                    if abs(local[0]) > 1.:
                        slip[k] = max(slip[k], float(np.linalg.norm(at_contact[:2])))
        return forces, slip

    def step(self, load, perturb=None):
        t = self.data.time
        self.last_perturb = perturb
        force_input = self.apply_external_wrenches(load, t, perturb)
        total = self.data.xfrc_applied[:, :3].sum(axis=0).copy()
        mouse_begin = self.last_mouse_wrench[:, :3].sum(axis=0).copy()
        planar = total.copy()
        planar[2] = 0
        excess = planar * max(np.linalg.norm(planar) - self.safe, 0) / max(np.linalg.norm(planar), 1e-6)
        acc = (excess - self.cfg['body_damping'] * self.reference_velocity) / self.cfg['body_mass']
        acc *= min(1., self.cfg['body_acc_limit'] / max(np.linalg.norm(acc), 1e-12))
        self.reference_velocity += self.control_dt * acc
        self.reference_velocity *= min(1., self.cfg['body_vel_limit'] / max(np.linalg.norm(self.reference_velocity), 1e-12))
        start = time.perf_counter()
        raw = self.session.run(['action'], {'policy': self.current_obs})[0]
        self.inference_times.append(time.perf_counter() - start)
        self.action.begin(raw)
        max_torque = 0.
        for substep in range(self.decimation):
            target = self.action.target(substep)
            self.data.ctrl[self.aids] = target
            force_input = self.apply_external_wrenches(load, t, perturb)
            mujoco.mj_step(self.model, self.data)
            # Refresh xposes/COM at the end of the step for observation timing.
            mujoco.mj_forward(self.model, self.data)
            linear, _ = self.velocity()
            self.obs.post_physics(self.q, linear, substep)
            max_torque = max(max_torque, float(np.max(np.abs(self.data.qfrc_actuator[self.vids]))))
        linear, angular = self.velocity()
        self.obs.update(self.rotation, linear, angular)
        self.current_obs = self.obs.observation(self.rotation, self.action.buffer, self.safe, self.rc_yaw_rate)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.current_obs).all():
            raise RuntimeError('Non-finite physics or observation; aborting')
        gravity = self.rotation.T @ [0., 0., -1.]
        root_pos = self.data.xpos[self.root].copy()
        self.trajectory.update(root_pos)
        fallen = bool(root_pos[2] < .5 or np.linalg.norm(gravity[:2]) > .8)
        foot, slip = self.foot_contact()
        row = dict(time=float(self.data.time), x=root_pos[0], y=root_pos[1], z=root_pos[2],
                   root_dx=self.trajectory.delta[0], root_dy=self.trajectory.delta[1],
                   root_displacement_m=self.trajectory.displacement, root_path_length_m=self.trajectory.path_length,
                   vx=linear[0], vy=linear[1], vz=linear[2], yaw=np.arctan2(self.rotation[1, 0], self.rotation[0, 0]),
                   tilt=float(np.arccos(np.clip(self.rotation[2, 2], -1, 1))),
                   fx=total[0], fy=total[1], fz=total[2], safe=self.safe,
                   constant_active=bool(self.constant_force and self.constant_force.active),
                   constant_body=self.constant_force.body if self.constant_force else '',
                   constant_fx=self.last_constant_force[0], constant_fy=self.last_constant_force[1], constant_fz=self.last_constant_force[2],
                   mouse_fx=mouse_begin[0], mouse_fy=mouse_begin[1], mouse_fz=mouse_begin[2],
                   mouse_body=self.model.body(perturb.select).name if perturb is not None and perturb.select > 0 else '',
                   mouse_active=bool(perturb is not None and (perturb.active or perturb.active2)),
                   vref_x=self.reference_velocity[0], vref_y=self.reference_velocity[1],
                   velocity_error=float(np.linalg.norm(linear[:2] - self.reference_velocity[:2])),
                   left_fz=foot[0, 2], right_fz=foot[1, 2],
                   left_contact_slip=slip[0], right_contact_slip=slip[1],
                   max_abs_action=float(np.max(np.abs(raw))), max_abs_torque=max_torque, fallen=fallen)
        for side in ('left', 'right'):
            body = self.model.body(side + '_hand_mimic').id
            for axis, value in zip('xyz', self.data.xpos[body]):
                row[f'{side}_hand_{axis}'] = value
            for axis, value in zip('xyz', self.data.xipos[body]):
                row[f'{side}_hand_com_{axis}'] = value
            local = self.rotation.T @ (self.data.xpos[body] - root_pos)
            for axis, value in zip('xyz', local):
                row[f'{side}_hand_local_{axis}'] = value
        for side, body in zip(('left', 'right'), self.feet):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            row[f'{side}_foot_speed'] = float(np.linalg.norm(velocity[3:5]))
            for axis, value in zip('xyz', self.data.xpos[body]):
                row[f'{side}_foot_{axis}'] = value
        for body in self.interaction_bodies:
            for axis, value in zip('xyz', force_input.get(body, np.zeros(3))):
                row[f'{body}_force_last_{axis}'] = value
        row['mouse_force_last_N'] = float(np.linalg.norm(self.last_mouse_wrench[:, :3].sum(axis=0)))
        row['mouse_torque_last_Nm'] = float(np.linalg.norm(self.last_mouse_wrench[:, 3:].sum(axis=0)))
        return row


class Load:
    def __init__(self, sim, mode, bodies, magnitude, direction, start, end, ramp, stiffness, offset):
        self.mode, self.bodies = mode, bodies
        if any(b not in sim.interaction_bodies for b in bodies):
            raise ValueError(f'Force body must be one of {sim.interaction_bodies}')
        self.magnitude, self.start, self.end, self.ramp = magnitude, start, end, ramp
        self.direction = np.asarray(direction, dtype=float)
        self.direction /= np.linalg.norm(self.direction)
        self.stiffness, self.offset = stiffness, offset
        # Source spring anchors live in root coordinates, not fixed world.
        rotation = sim.rotation
        self.anchor_local = {b: rotation.T @ (sim.data.xpos[sim.model.body(b).id] - sim.data.xpos[sim.root])
                             + self.direction * offset for b in bodies}

    def forces(self, sim, t):
        scale = envelope(t, self.start, self.end, self.ramp)
        if self.mode == 'off' or not scale:
            return {}
        if self.mode == 'stable':
            return {b: self.direction * self.magnitude * scale for b in self.bodies}
        forces = {b: self.stiffness * scale * (sim.data.xpos[sim.root] + sim.rotation @ self.anchor_local[b]
                                               - sim.data.xpos[sim.model.body(b).id]) for b in self.bodies}
        # Source cap: first each point at 60 N, then norm of vector sum at 60 N.
        forces = {b: f * min(1., 60 / max(np.linalg.norm(f), 1e-12)) for b, f in forces.items()}
        factor = min(1., 60 / max(np.linalg.norm(sum(forces.values(), np.zeros(3))), 1e-12))
        return {b: f * factor for b, f in forces.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-dir', required=True, type=Path)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--xml', type=Path, help='Override generated training-USD model; requires named joints and hand bodies')
    p.add_argument('--duration', type=float, default=None, help='GUI default: until window closes; headless default: 15s. GUI --duration 0 is unlimited.')
    p.add_argument('--physics-dt', type=float, help='Must match metadata; this profile preserves source substep timing')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--video', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--safe', type=float, default=15.)
    p.add_argument('--rc-yaw-rate', type=float, default=0.0, help='Operator RC yaw-rate command in rad/s (follow_pull mode)')
    p.add_argument('--force-mode', choices=['off', 'stable', 'spring'], default='off')
    p.add_argument('--force-bodies', nargs='+', default=['left_hand_mimic'])
    p.add_argument('--force', type=float, default=10., help='N PER selected body; stable mode')
    p.add_argument('--direction', nargs=3, type=float, default=[1., 0., 0.], help='World direction for stable; initial root direction for spring')
    p.add_argument('--start', type=float, default=3.)
    p.add_argument('--end', type=float, default=12.)
    p.add_argument('--ramp', type=float, default=1.)
    p.add_argument('--spring-k', type=float, default=100.)
    p.add_argument('--spring-offset', type=float, default=.2)
    p.add_argument('--observation-noise', action='store_true', help='Enable source observation noise for robustness tests')
    p.add_argument('--randomize-action', action='store_true', help='Source delay sampling and alpha random walk')
    p.add_argument('--delay', type=int, default=None, help='Fixed physics-step delay, default zero')
    p.add_argument('--allow-fall', action='store_true', help='Keep simulating after termination for diagnostics')
    args = p.parse_args(argv)
    if args.duration is None:
        args.duration = 15. if args.headless else 0.
    numbers = [args.duration, args.safe, args.force, args.start, args.end, args.ramp, args.spring_k, args.spring_offset, *args.direction]
    if not np.isfinite(numbers).all() or args.duration < 0 or not 5 <= args.safe <= 15 or min(args.force, args.start, args.ramp, args.spring_k, args.spring_offset) < 0:
        p.error('Parameters must be finite; duration >= 0, safe in 5..15, loads/times non-negative')
    if args.headless and args.duration == 0:
        p.error('Headless runs require a positive duration')
    if args.physics_dt is not None and (not np.isfinite(args.physics_dt) or args.physics_dt <= 0):
        p.error('physics-dt must be finite and positive')
    if len(set(args.force_bodies)) != len(args.force_bodies):
        p.error('force-bodies must not contain duplicates')
    if args.end <= args.start or 2 * args.ramp > args.end - args.start or np.linalg.norm(args.direction) < 1e-9:
        p.error('Require end > start, 2*ramp <= end-start, and nonzero direction')
    sim = Simulation(args.export_dir, args.config, args.xml, args.physics_dt, args.seed, args.safe,
                     args.observation_noise, args.randomize_action, args.delay)
    sim.rc_yaw_rate = float(args.rc_yaw_rate)
    load = Load(sim, args.force_mode, args.force_bodies, args.force, args.direction,
                args.start, args.end, args.ramp, args.spring_k, args.spring_offset)
    output = args.output_dir or Path('outputs/sim2sim') / time.strftime('%Y%m%d-%H%M%S')
    output.mkdir(parents=True, exist_ok=True)
    runtime = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   versions=dict(mujoco=mujoco.__version__, onnxruntime=ort.__version__, numpy=np.__version__),
                   asset=str(sim.xml), policy_sha256=hashlib.sha256((sim.export_dir / 'policy.onnx').read_bytes()).hexdigest(),
                   config=sim.cfg, metadata=sim.meta, profile='isaac_settle_v3',
                   initial_observation='all zeros, matching Isaac Env._reset',
                   root_velocity='root rigid-body COM velocity (IsaacLab 2.2 alias)', delay=sim.action.delay,
                   notes='Nominal gains; no training domain randomization. Deterministic noise-free default. Inference parity does not establish behavior equivalence.')
    (output / 'run.json').write_text(json.dumps(runtime, indent=2))
    viewer = renderer = writer = None
    rows = []
    print(f'[Sim2Sim] CPU: policy [1,{sim.current_obs.shape[-1]}] -> action [1,29]; dt={sim.dt:g}, control_dt={sim.control_dt:g}', flush=True)
    print(f'[Sim2Sim] Logs: {output.resolve()}', flush=True)
    wall_start = time.perf_counter()
    keys = queue.SimpleQueue()
    paused, episode = False, 0
    try:
        if not args.headless:
            from mujoco import viewer as mj_viewer
            viewer = mj_viewer.launch_passive(sim.model, sim.data, key_callback=keys.put)
            sim.constant_force = ConstantForce(sim.interaction_bodies)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.7, 135, -18
            print('[Mouse] Double-left-click a link, then Ctrl+right-drag to push/pull; Shift changes drag plane. Ctrl+left-drag applies torque. Space=pause, R=reset, Q=quit.', flush=True)
            print('[Constant force] B: cycle training points | J: bind selected link | 1/2/3/4: 5/10/15/25N | U/I: -/+1N | X/Y/Z: world axis | V: reverse | F: on/off | 0: release', flush=True)
            print('[RC Yaw (follow_pull)] A: turn left (+0.6 rad/s) | D: turn right (-0.6 rad/s) | S: stop turn (0.0)', flush=True)
            update_overlay(viewer, sim, False)
            viewer.sync()
        if args.video:
            import imageio.v2 as imageio
            args.video.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(args.video), fps=50, macro_block_size=1)
            renderer = mujoco.Renderer(sim.model, height=720, width=960)
        with (output / 'motion.csv').open('w', newline='') as stream:
            csv_writer = None
            next_deadline = time.perf_counter()
            steps = range(int(np.ceil(args.duration / sim.control_dt))) if args.duration else itertools.count()
            for step in steps:
                if viewer and not viewer.is_running():
                    break
                quit_requested = False
                while not keys.empty():
                    key = keys.get()
                    if key == ord('Q'):
                        quit_requested = True
                    elif key == ord('A'):
                        sim.rc_yaw_rate = 0.6
                        print('[RC Yaw] Turn LEFT (+0.6 rad/s)', flush=True)
                    elif key == ord('D'):
                        sim.rc_yaw_rate = -0.6
                        print('[RC Yaw] Turn RIGHT (-0.6 rad/s)', flush=True)
                    elif key == ord('S'):
                        sim.rc_yaw_rate = 0.0
                        print('[RC Yaw] Stop turn (0.0 rad/s)', flush=True)
                    elif handle_force_key(viewer, sim, key):
                        pass
                    elif key == 32:
                        paused = not paused
                    elif key == ord('R'):
                        with viewer.lock():
                            viewer.perturb.active = 0
                            viewer.perturb.active2 = 0
                            sim.reset()
                        load = Load(sim, args.force_mode, args.force_bodies, args.force, args.direction,
                                    args.start, args.end, args.ramp, args.spring_k, args.spring_offset)
                        episode += 1
                        print('[Sim2Sim] Reset to initial pose and cleared policy/action histories.', flush=True)
                if quit_requested:
                    break
                while viewer and paused and viewer.is_running():
                    update_overlay(viewer, sim, True)
                    viewer.sync()
                    time.sleep(.02)
                    next_deadline = time.perf_counter()
                    if not keys.empty():
                        key = keys.get()
                        if handle_force_key(viewer, sim, key):
                            pass
                        elif key == 32:
                            paused = False
                        elif key == ord('Q'):
                            quit_requested = True
                            break
                        elif key == ord('R'):
                            with viewer.lock():
                                viewer.perturb.active = viewer.perturb.active2 = 0
                                sim.reset()
                            load = Load(sim, args.force_mode, args.force_bodies, args.force, args.direction,
                                        args.start, args.end, args.ramp, args.spring_k, args.spring_offset)
                            episode += 1
                            paused = False
                if quit_requested or (viewer and not viewer.is_running()):
                    break
                perturb = None
                if viewer:
                    with viewer.lock():
                        perturb = copy.copy(viewer.perturb)
                        if sim.constant_force.active:
                            perturb.active = perturb.active2 = 0
                row = sim.step(load, perturb)
                row['episode'] = episode
                row['elapsed_simulation'] = (len(rows) + 1) * sim.control_dt
                rows.append(row)
                if csv_writer is None:
                    csv_writer = csv.DictWriter(stream, fieldnames=list(row))
                    csv_writer.writeheader()
                csv_writer.writerow(row)
                if step % 50 == 0:
                    stream.flush()
                    print(f"t={row['time']:5.2f}s z={row['z']:.3f} speed={np.hypot(row['vx'], row['vy']):.3f} Fxy={np.hypot(row['fx'], row['fy']):.1f}N tilt={row['tilt']:.3f}", flush=True)
                if viewer:
                    viewer.cam.lookat[:] = sim.data.xpos[sim.root]
                    with viewer.lock():
                        viewer.user_scn.ngeom = 0
                        draw_forces(viewer.user_scn, sim, load)
                        draw_trajectory(viewer.user_scn, sim.trajectory)
                    update_overlay(viewer, sim, paused)
                    viewer.sync()
                    next_deadline += sim.control_dt
                    time.sleep(max(0., next_deadline - time.perf_counter()))
                if renderer:
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = sim.data.xpos[sim.root]
                    camera.distance, camera.azimuth, camera.elevation = 2.7, 135, -18
                    renderer.update_scene(sim.data, camera=camera)
                    draw_forces(renderer.scene, sim, load)
                    draw_trajectory(renderer.scene, sim.trajectory)
                    writer.append_data(renderer.render())
                if row['fallen'] and not args.allow_fall:
                    if viewer:
                        paused = True
                        print(f"[Sim2Sim] Fall at t={row['time']:.2f}s. Paused; press R to reset, or Q to quit.", flush=True)
                    else:
                        print(f"[Sim2Sim] Fall termination at t={row['time']:.2f}s", flush=True)
                        break
    finally:
        if viewer:
            viewer.close()
        if renderer:
            renderer.close()
        if writer:
            writer.close()
    elapsed = time.perf_counter() - wall_start
    if not rows:
        raise RuntimeError('No simulation steps completed')
    inference = np.asarray(sim.inference_times) * 1000
    summary = dict(completed_duration=len(rows) * sim.control_dt, last_episode_time=rows[-1]['time'], requested_duration=args.duration,
                   last_episode_displacement_m=sim.trajectory.displacement,
                   last_episode_path_length_m=sim.trajectory.path_length,
                   elapsed_simulation=len(rows) * sim.control_dt, episodes=episode + 1,
                   fallen=any(r['fallen'] for r in rows), min_root_height=min(r['z'] for r in rows),
                   max_tilt_rad=max(r['tilt'] for r in rows), wall_seconds=elapsed,
                   simulation_seconds_per_wall_second=len(rows) * sim.control_dt / elapsed,
                   inference_ms_mean=float(inference.mean()), inference_ms_p99=float(np.quantile(inference, .99)),
                   observation_dim=sim.current_obs.shape[-1], no_force_speed_mean=float(np.mean([np.hypot(r['vx'], r['vy']) for r in rows if np.hypot(r['fx'], r['fy']) < 1e-6])) if any(np.hypot(r['fx'], r['fy']) < 1e-6 for r in rows) else None)
    plateau = [r for r in rows if r['episode'] == episode and args.start + args.ramp <= r['time'] <= args.end - args.ramp]
    if args.force_mode != 'off' and plateau:
        summary['hold'] = dict(speed_mean=float(np.mean([np.hypot(r['vx'], r['vy']) for r in plateau])),
                               vx_mean=float(np.mean([r['vx'] for r in plateau])), vy_mean=float(np.mean([r['vy'] for r in plateau])),
                               reference_speed_mean=float(np.mean([np.hypot(r['vref_x'], r['vref_y']) for r in plateau])),
                               velocity_error_mean=float(np.mean([r['velocity_error'] for r in plateau])))
        steady = [r for r in plateau if r['time'] >= args.start + args.ramp + 3.]
        if steady:
            summary['steady'] = dict(vx_mean=float(np.mean([r['vx'] for r in steady])),
                                     vy_mean=float(np.mean([r['vy'] for r in steady])),
                                     reference_speed_mean=float(np.mean([np.hypot(r['vref_x'], r['vref_y']) for r in steady])),
                                     velocity_error_mean=float(np.mean([r['velocity_error'] for r in steady])))
            for side in ('left', 'right'):
                contact = [r for r in steady if r[f'{side}_fz'] > 1.]
                summary['steady'][f'{side}_contact_slip_mean'] = float(np.mean([r[f'{side}_contact_slip'] for r in contact])) if contact else None
    recovery = [r for r in rows if r['episode'] == episode and r['time'] >= max(args.end + 1., rows[-1]['time'] - 1.)]
    if recovery:
        summary['recovery_speed_mean'] = float(np.mean([np.hypot(r['vx'], r['vy']) for r in recovery]))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('[Sim2Sim] ' + json.dumps(summary, indent=2), flush=True)
    return summary


def handle_force_key(viewer, sim, key):
    with viewer.lock():
        selected = viewer.perturb.select
        name = sim.model.body(selected).name if selected > 0 else None
        handled = sim.constant_force.handle_key(key, name)
        if handled and sim.constant_force.active:
            # Clear the native drag so it cannot add a spring to the constant
            # force. Scripted CLI loads, if explicitly requested, still add.
            viewer.perturb.active = viewer.perturb.active2 = 0
    return handled


def update_overlay(viewer, sim, paused):
    with viewer.lock():
        selected = viewer.perturb.select
        name = sim.model.body(selected).name if selected > 0 else '(double-click a link)'
    force = np.linalg.norm(sim.last_mouse_wrench[:, :3].sum(axis=0))
    cf = sim.constant_force
    status = 'PAUSED' if paused else 'Policy running'
    text = (f'Selected: {name} | Mouse: {force:.1f} N | Safe: {sim.safe:g} N\n'
            f'Constant: {"ON" if cf.active else "OFF"} | Target: {cf.body} | Set: {cf.magnitude:g} N | '
            f'World direction: {cf.direction.tolist()} | Applied: {np.linalg.norm(sim.last_constant_force):.1f} N\n'
            'F: on/off | 0: release | B: training point | J: bind selected link\n'
            '1/2/3/4: 5/10/15/25N | U/I: -/+1N | X/Y/Z: axis | V: reverse\n'
            'Mouse spring (constant OFF): Ctrl+right-drag | +Shift: other plane | Ctrl+left-drag: torque')
    if cf.message:
        text += '\n' + cf.message
    trail = sim.trajectory
    distances = (f'Displacement: {trail.displacement:.3f} m\n'
                 f'Path length: {trail.path_length:.3f} m\n'
                 f'dX: {trail.delta[0]:+.3f} m | dY: {trail.delta[1]:+.3f} m\n'
                 'Since R/reset | horizontal pelvis path\nCyan: trail | Yellow: start | Magenta: current')
    viewer.set_texts([(None, None, status + ' | Space: pause | R: reset | Q: quit', text),
                     (None, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT, distances, '')])


def draw_trajectory(scene, trajectory):
    """Draw on the ground, leaving model and force geometry untouched."""
    points = trajectory.display_points()
    for a, b in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        if np.linalg.norm(b - a) < 1e-8:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                           np.eye(3).ravel(), np.array([.05, .9, 1., 1.]))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .006, np.r_[a, .015], np.r_[b, .015])
        scene.ngeom += 1
    for xy, color in [(trajectory.origin, [1., .85, .05, 1.]),
                      (trajectory.current, [1., .15, .7, 1.])]:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.array([.025] * 3), np.r_[xy, .025], np.eye(3).ravel(), np.array(color))
        scene.ngeom += 1


def draw_forces(scene, sim, load):
    # Renderer starts with its model geoms; passive viewer's user scene starts
    # empty and must be cleared each frame.
    if scene.maxgeom == 0:
        return
    if sim.constant_force is not None and np.linalg.norm(sim.last_constant_force) > 1e-8 and scene.ngeom < scene.maxgeom:
        start = sim.data.xipos[sim.model.body(sim.constant_force.body).id].copy()
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([.2, 1., .35, 1.]))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .014, start, start + sim.last_constant_force * .012)
        scene.ngeom += 1
    if sim.last_perturb is not None:
        pert = sim.last_perturb
        if pert.select > 0 and np.linalg.norm(sim.last_mouse_wrench[pert.select, :3]) > 1e-8 and scene.ngeom < scene.maxgeom:
            start = sim.data.xpos[pert.select] + sim.data.xmat[pert.select].reshape(3, 3) @ pert.localpos
            end = start + sim.last_mouse_wrench[pert.select, :3] * .012
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1., .55, .1, 1.]))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .012, start, end)
            scene.ngeom += 1
    for name, force in load.forces(sim, sim.data.time).items():
        if np.linalg.norm(force) < 1e-8 or scene.ngeom >= scene.maxgeom:
            continue
        start = sim.data.xipos[sim.model.body(name).id].copy()
        end = start + force * .012
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([.15, .55, 1., 1.]))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .012, start, end)
        scene.ngeom += 1


if __name__ == '__main__':
    main()
