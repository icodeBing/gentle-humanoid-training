"""Official mjlab Unitree G1 lower-body gait & posture shaping for flat-ground SETTLE."""

import re

import torch


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLE_GEOMS = tuple(tuple(f"{side}_foot{i}_collision" for i in range(1, 8))
                   for side in ("left", "right"))

# Official mjlab Unitree G1 flat-ground walking per-joint posture tolerances,
# scoped to waist + lower body so upper-body compliance stays unconstrained.
G1_LOWER_JOINT_PATTERN = r".*(waist|hip|knee|ankle).*"
G1_STD_STANDING = {r".*": 0.05}
G1_STD_WALKING = {
    r".*hip_pitch.*": 0.30,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.10,
    r".*knee.*": 0.35,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.10,
    r".*waist_yaw.*": 0.20,
    r".*waist_roll.*": 0.08,
    r".*waist_pitch.*": 0.10,
}


def sole_kinematics(centers, axes, sizes, foot_pos, foot_lin_vel, foot_ang_vel, ground_z):
    """Find the lowest capsule surface per foot and estimate velocity near it."""
    radius, half_length = sizes.unbind(-1)
    axis_z = axes[..., 2]
    bottom_z = centers[..., 2] - half_length * axis_z.abs() - radius
    sole_z = bottom_z.amin(-1)
    # A capsule's lowest sphere lies at the lower end (or anywhere along a
    # level axis). Blend near level to avoid a velocity jump at heel/toe switch.
    offset = -half_length * (axis_z / .05).clamp(-1., 1.)
    lever = centers - foot_pos.unsqueeze(-2) + axes * offset.unsqueeze(-1)
    lever[..., 2] -= radius
    velocity = foot_lin_vel.unsqueeze(-2) + torch.cross(
        foot_ang_vel.unsqueeze(-2).expand_as(lever), lever, dim=-1)
    # Several capsules may touch at once. Weight squared-speed diagnostics
    # by proximity to the lowest surface without canceling opposite motion.
    near_ground = (1. - (bottom_z - sole_z.unsqueeze(-1)) / .005).clamp(0., 1.)
    speed_sq = velocity[..., :2].square().sum(-1)
    sole_speed = ((near_ground * speed_sq).sum(-1) / near_ground.sum(-1)).sqrt()
    return sole_z - ground_z, sole_speed


class GaitFeet:
    """Read the actual G1 foot capsule geometry, link velocity and ground load."""

    def __init__(self, env):
        import mujoco

        self.env = env
        self.robot = env.scene["robot"]
        self.sensor = env.scene["feet_ground_contact"]
        self.body_ids = [self.robot.body_names.index(name) for name in FEET]
        self.sensor_ids = [self.sensor.primary_names.index(name) for name in FEET]
        local_ids = [[self.robot.geom_names.index(name) for name in foot] for foot in SOLE_GEOMS]
        self.geom_ids = self.robot.indexing.geom_ids[torch.tensor(local_ids, device=env.device)]
        model = env.sim.mj_model
        ids = self.geom_ids.cpu().numpy()
        if not (model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_CAPSULE).all():
            raise ValueError("G1 gait requires capsule collision geoms for both feet")
        self.geom_sizes = torch.as_tensor(model.geom_size[ids, :2], dtype=torch.float32, device=env.device)
        weight = model.body_mass.sum() * abs(model.opt.gravity[2])
        self.body_weight = float(weight)

    def sample(self):
        d, sim = self.robot.data, self.env.sim.data
        foot_velocity = d.body_link_lin_vel_w[:, self.body_ids]
        clearance, sole_speed = sole_kinematics(
            sim.geom_xpos[:, self.geom_ids], sim.geom_xmat[:, self.geom_ids][..., 2],
            self.geom_sizes, d.body_link_pos_w[:, self.body_ids], foot_velocity,
            d.body_link_ang_vel_w[:, self.body_ids], self.env.scene.env_origins[:, 2:3],
        )
        sensor = self.sensor.data
        # Primary-vs-terrain net force is normally negative in z on this asset.
        normal_load = sensor.force[:, self.sensor_ids, 2].abs() / self.body_weight
        contact = sensor.current_contact_time[:, self.sensor_ids] > 0
        return clearance, sole_speed, normal_load, contact, foot_velocity


def resolve_joint_stds(joint_names, std_map):
    """Resolve regex-keyed per-joint stds for waist + lower-body joints."""
    ids, stds = [], []
    for i, name in enumerate(joint_names):
        if not re.match(G1_LOWER_JOINT_PATTERN, name):
            continue
        matched = None
        for pattern, val in std_map.items():
            if re.match(pattern, name):
                matched = float(val)
                break
        if matched is None:
            raise ValueError(f"No posture std matched lower-body joint {name!r}")
        ids.append(i)
        stds.append(matched)
    return ids, stds


G1_STD_SQUAT_SCALE = {
    r".*hip_pitch.*": 0.60,
    r".*knee.*": 1.00,
    r".*ankle_pitch.*": 0.60,
    r".*": 0.0,
}


def variable_posture_reward(joint_pos, default_pos, target_speed, std_standing, std_walking,
                            walking_threshold=0.05, squat_std=None):
    """Official mjlab variable_posture: exp(-mean((q - q_def)^2 / std^2))."""
    walking = (target_speed >= walking_threshold).to(joint_pos.dtype).reshape(-1, 1)
    std = std_standing * (1. - walking) + std_walking * walking
    if squat_std is not None:
        std = torch.maximum(std, squat_std)
    err_sq = (joint_pos - default_pos).square()
    return torch.exp(-(err_sq / std.square()).mean(dim=-1))


class LowerBodyVariablePosture:
    """Official mjlab G1 variable_posture restricted to waist + lower body."""

    def __init__(self, cfg, env):
        self.task = env.command_manager.get_term("settle").task
        robot = env.scene["robot"]
        ids, walk_stds = resolve_joint_stds(robot.joint_names, G1_STD_WALKING)
        _, stand_stds = resolve_joint_stds(robot.joint_names, G1_STD_STANDING)
        _, squat_scales = resolve_joint_stds(robot.joint_names, G1_STD_SQUAT_SCALE)
        self.joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        self.std_standing = torch.tensor(stand_stds, device=env.device, dtype=torch.float32).unsqueeze(0)
        self.std_walking = torch.tensor(walk_stds, device=env.device, dtype=torch.float32).unsqueeze(0)
        self.squat_std_unit = torch.tensor(squat_scales, device=env.device, dtype=torch.float32).unsqueeze(0)

    def __call__(self, env, walking_threshold=0.05, squat_relax_std=0.0, squat_relax_drop_m=0.02):
        robot = env.scene["robot"]
        target_speed = self.task.effective_stepping_speed()
        squat_std = None
        if squat_relax_std > 0.0 and getattr(self.task, "dual_spring_height", False):
            target_h = self.task._reward_value("root_height", self.task.root_height_ref)
            pelvis_drop = (self.task.base_root_height_ref - target_h).clamp_min(0.0)
            alpha = (pelvis_drop / max(float(squat_relax_drop_m), 1e-4)).clamp(0.0, 1.0)
            squat_std = alpha * self.squat_std_unit * float(squat_relax_std)
        return variable_posture_reward(
            robot.data.joint_pos[:, self.joint_ids],
            robot.data.default_joint_pos[:, self.joint_ids],
            target_speed, self.std_standing, self.std_walking, walking_threshold,
            squat_std=squat_std,
        )


def gait_terms(target, foot_velocity, clearance, sole_speed, contact, peak_heights, first_contact,
               command_threshold=0.05, target_height=0.08, last_air_time=None,
               air_time_min=0.15, root_velocity=None, target_yaw_rate=None,
               root_yaw_rate=None, turn_stepping_radius=0.20):
    """Official mjlab G1 flat-ground gait penalties + anti-shuffling air-time gating."""
    target_speed = target.norm(dim=-1)
    translating = target_speed > command_threshold
    eff_speed = target_speed
    if target_yaw_rate is not None:
        eff_speed = eff_speed + turn_stepping_radius * target_yaw_rate.abs()
    active = (eff_speed > command_threshold).to(clearance.dtype)
    height = clearance.clamp_min(0.)

    # Official feet_clearance: sum(|foot_height - target_height| * ||foot_vel_xy||) * active
    vel_xy_norm = foot_velocity[..., :2].norm(dim=-1)
    clearance_cost = (torch.abs(height - target_height) * vel_xy_norm).sum(dim=-1) * active

    # Official feet_swing_height: track peak height in air; penalize (peak / target - 1)^2 at landing.
    in_air = ~contact
    new_peaks = torch.where(in_air, torch.maximum(peak_heights, height), peak_heights)
    swing_err = new_peaks / target_height - 1.0
    swing_height_cost = (swing_err.square().clamp_max(4.) * first_contact.to(clearance.dtype)).sum(dim=-1) * active
    next_peaks = torch.where(first_contact, torch.zeros_like(new_peaks), new_peaks)

    # Bidirectional touchdown air-time gating: penalize < air_time_min shuffling, cap reward at +0.12 s.
    if last_air_time is not None:
        air_delta = (last_air_time - air_time_min).clamp(-.10, .12) * first_contact.to(clearance.dtype)
        if root_velocity is not None:
            direction = target / target_speed.clamp_min(1e-6).unsqueeze(-1)
            root_fwd = (root_velocity * direction).sum(dim=-1)
            fwd_progress = (root_fwd / target_speed.clamp_min(command_threshold)).clamp(0., 1.)
        else:
            fwd_progress = torch.ones_like(active)
        if target_yaw_rate is not None and root_yaw_rate is not None:
            yaw_progress = ((root_yaw_rate * target_yaw_rate) / target_yaw_rate.square().clamp_min(0.15**2)).clamp(0., 1.)
            progress = torch.where(translating, fwd_progress, yaw_progress)
        else:
            progress = fwd_progress
        air_time = (air_delta.clamp_min(0.).sum(dim=-1) * progress
                    + air_delta.clamp_max(0.).sum(dim=-1)) * active
    else:
        air_time = torch.zeros_like(active)

    # Official feet_slip: sum(sole_xy_speed^2 * in_contact) * active
    slip_cost = (sole_speed.square() * contact.to(clearance.dtype)).sum(dim=-1) * active
    return -clearance_cost, -swing_height_cost, -slip_cost, air_time, new_peaks, next_peaks, active


class GaitReward:
    """Official mjlab G1 gait reward bundle + physical diagnostics."""

    def __init__(self, cfg, env):
        self.task = env.command_manager.get_term("settle").task
        if cfg.params["target_height_m"] <= 0.:
            raise ValueError("Gait target_height_m must be positive")
        self.feet = GaitFeet(env)
        self.peak_heights = torch.zeros(env.num_envs, 2, device=env.device, dtype=torch.float32)
        self.sums = torch.zeros(11, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.peak_heights.zero_()
        else:
            self.peak_heights[env_ids] = 0.

    def __call__(self, env, *, clearance_weight, swing_height_weight, slip_weight,
                 target_height_m, command_threshold_m_s, air_time_weight=1.0, air_time_min_s=0.15):
        task = self.task
        target = task._reward_value("velocity", task.root_vel_ref_w)[:, :2]
        clearance, sole_speed, load, contact, foot_velocity = self.feet.sample()
        just_reset = env.episode_length_buf <= 1
        if just_reset.any():
            self.peak_heights[just_reset] = 0.
        sensor = self.feet.sensor
        first_contact = sensor.compute_first_contact(env.step_dt)[:, self.feet.sensor_ids]
        last_air_time = sensor.data.last_air_time[:, self.feet.sensor_ids]
        clearance_r, swing_height_r, slip_r, air_time_r, peaks_at_step, next_peaks, active_f = gait_terms(
            target, foot_velocity, clearance, sole_speed, contact, self.peak_heights,
            first_contact, command_threshold=command_threshold_m_s, target_height=target_height_m,
            last_air_time=last_air_time, air_time_min=air_time_min_s,
            root_velocity=task.root_velocity_w()[:, :2],
            target_yaw_rate=task._reward_value("target_yaw_rate", task.target_yaw_rate),
            root_yaw_rate=task.asset.data.root_ang_vel_w[:, 2],
            turn_stepping_radius=task.turn_stepping_radius,
        )
        self.peak_heights = next_peaks
        # Normalize single-frame touchdown events by 1/step_dt so their episode
        # contribution is not shrunk 50x by scale_rewards_by_dt=True.
        swing_height_rate = swing_height_r / env.step_dt
        air_time_rate = air_time_r / env.step_dt
        total = (clearance_weight * clearance_r + swing_height_weight * swing_height_rate
                 + slip_weight * slip_r + air_time_weight * air_time_rate)

        active = active_f > 0
        support = ((load - .10) / .25).clamp(0., 1.) * contact
        bearing = (support >= .5) & active.unsqueeze(-1)
        swinging = (~contact) & contact.flip(-1) & active.unsqueeze(-1)
        moving_td = first_contact & active.unsqueeze(-1)
        self.sums += torch.stack([
            active.sum(), bearing.sum(), (sole_speed * bearing).sum(),
            swinging.sum(), (clearance.clamp_min(0.) * swinging).sum(),
            ((contact.sum(-1) == 1) & active).sum(),
            ((~contact.any(-1)) & active).sum(),
            moving_td.sum(), (last_air_time * moving_td).sum(),
            (peaks_at_step * moving_td).sum(),
            total[active].sum() if active.any() else torch.tensor(0., device=env.device),
        ])
        return total

    def tracking_diagnostics(self):
        s = self.sums
        names = ("moving_samples", "moving_loaded_slip_speed_m_s", "moving_swing_clearance_m",
                 "moving_single_support_fraction", "moving_flight_fraction",
                 "moving_touchdown_air_time_s", "moving_peak_height_m", "moving_gait_reward")
        moving = s[0].clamp_min(1)
        td = s[7].clamp_min(1)
        values = torch.stack([
            s[0], s[2] / s[1].clamp_min(1), s[4] / s[3].clamp_min(1),
            s[5] / moving, s[6] / moving, s[8] / td, s[9] / td, s[10] / moving,
        ]).cpu().tolist()
        s.zero_()
        return {f"gait/{name}": val for name, val in zip(names, values)}
