"""Observation and action timing matching the Isaac SETTLE v3 student."""
import numpy as np


TERMS = ('command', 'heading_command', 'target_joint_pos_obs', 'target_projected_gravity_b',
         'root_linvel_b', 'root_linvel_history', 'root_ang_vel_history',
         'projected_gravity_history', 'joint_pos_history', 'prev_actions')
SENSORLESS_TERMS = tuple(k for k in TERMS if k not in ('root_linvel_b', 'root_linvel_history'))


class Proprioception:
    def __init__(self, meta, initial_q, initial_rotation, noise=False, seed=0):
        self.terms = meta['observation_terms']
        if tuple(self.terms) not in (TERMS, SENSORLESS_TERMS):
            raise ValueError('Unsupported observation schema/order; expected Isaac threshold SETTLE v3. Matching dimension alone is insufficient.')
        self.default = np.asarray(meta['default_joint_pos'], dtype=np.float64)
        self.heading_mode = str(meta.get('heading_mode', 'fixed'))
        self.heading_turn_gain = float(meta.get('heading_turn_gain', 1.2))
        self.heading_reference = initial_rotation[:2, 0].copy()
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.ema_world = np.zeros(3)
        self.history = {}
        initial = {'root_linvel_history': np.zeros(3), 'root_ang_vel_history': np.zeros(3),
                   'projected_gravity_history': initial_rotation.T @ [0., 0., -1.],
                   'joint_pos_history': initial_q}
        for name, value in initial.items():
            if name not in self.terms:
                continue
            steps = self.terms[name]['history_steps']
            self.history[name] = np.tile(value, (max(steps) + 1, 1)).astype(float)
        self.joint_samples = np.tile(initial_q, (2, 1)).astype(float)

    def post_physics(self, q, velocity_world, substep):
        if 'root_linvel_b' in self.terms:
            alpha = float(self.terms['root_linvel_b'].get('ema', 1.))
            self.ema_world = (1 - alpha) * self.ema_world + alpha * np.asarray(velocity_world)
        self.joint_samples[substep % 2] = q

    def update(self, rotation, velocity_world, angular_world):
        values = {'root_ang_vel_history': rotation.T @ angular_world,
                  'projected_gravity_history': rotation.T @ [0., 0., -1.],
                  'joint_pos_history': self.joint_samples.mean(axis=0)}
        if 'root_linvel_history' in self.history:
            values['root_linvel_history'] = rotation.T @ velocity_world
        for name, value in values.items():
            if name not in self.history:
                continue
            if self.noise:
                value = value + np.clip(self.rng.standard_normal(value.shape), -3, 3) * self.terms[name].get('noise_std', 0.)
                if name == 'projected_gravity_history':
                    value /= max(np.linalg.norm(value), 1e-12)
            self.history[name] = np.roll(self.history[name], 1, axis=0)
            self.history[name][0] = value

    def observation(self, rotation, actions, safe, rc_yaw_rate=0.0):
        if self.heading_mode == 'follow_pull':
            angle = float(np.clip(rc_yaw_rate / max(self.heading_turn_gain, 1e-3), -1.0, 1.0))
        else:
            current = rotation[:2, 0]
            ref = self.heading_reference
            # Source _heading_error is reference minus current heading.
            angle = np.arctan2(current[0] * ref[1] - current[1] * ref[0], np.dot(current, ref))
        values = {'command': np.array([safe]), 'heading_command': np.array([np.cos(angle), np.sin(angle)]),
                  'target_joint_pos_obs': self.default, 'target_projected_gravity_b': np.array([0., 0., -1.]),
                  'prev_actions': actions[:self.terms['prev_actions']['steps']].ravel()}
        if 'root_linvel_b' in self.terms:
            values['root_linvel_b'] = rotation.T @ self.ema_world
        for key, history in self.history.items():
            values[key] = history[self.terms[key]['history_steps']].ravel()
        return np.concatenate([values[key] for key in self.terms]).astype(np.float32)[None]


class ActionProcessor:
    def __init__(self, meta, config, decimation, seed=0, randomize=False, delay=None):
        self.default = np.asarray(meta['default_joint_pos'], dtype=float)
        self.scale = np.asarray(meta['resolved_action_scaling'], dtype=float)
        self.ids = np.array([meta['joint_names'].index(n) for n in meta['action_joint_names']])
        self.decimation = decimation
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        maximum = config['max_delay']
        self.delay = int(self.rng.integers(0, maximum + 1)) if randomize else (0 if delay is None else delay)
        if not 0 <= self.delay <= maximum:
            raise ValueError('delay must lie in the configured physics-step delay range')
        self.boot_remaining = self.delay if config['boot_protect'] else 0
        self.alpha = float(config['alpha'])
        self.buffer = np.zeros((max((maximum - 1) // decimation + 1, 3), len(self.ids)))
        self.applied = np.zeros(len(self.ids))

    def begin(self, raw):
        raw = np.asarray(raw).reshape(-1)
        if raw.shape != self.applied.shape or not np.isfinite(raw).all():
            raise ValueError('Invalid policy action shape or non-finite output')
        self.buffer = np.roll(self.buffer, 1, axis=0)
        self.buffer[0] = np.clip(raw, -10., 10.)
        if self.randomize:
            self.alpha = float(np.clip(self.alpha + self.rng.uniform(-self.config['alpha_jit_scale'], self.config['alpha_jit_scale']), *self.config['alpha_range']))

    def target(self, substep):
        idx = (self.delay - substep + self.decimation - 1) // self.decimation
        self.applied += self.alpha * (self.buffer[idx] - self.applied)
        target = self.default.copy()
        target[self.ids] += self.applied * self.scale
        if self.boot_remaining > 0:
            target[:] = self.default
            self.boot_remaining -= 1
        return target


def envelope(t, start, end, ramp):
    if t < start or t >= end:
        return 0.
    return min(1., (t - start) / ramp, (end - t) / ramp) if ramp else 1.
