"""Movement-only gait shaping for G1 on the mjlab flat-ground SETTLE task."""

import torch


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLE_GEOMS = tuple(tuple(f"{side}_foot{i}_collision" for i in range(1, 8))
                   for side in ("left", "right"))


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


def gait_terms(target, root_velocity, foot_velocity, clearance, sole_speed, load, contact,
               balance, moving_threshold, full_speed, clearance_target, slip_scale):
    """Shape forward swing, support and slip without imposing a gait clock."""
    target_speed = target.norm(dim=-1, keepdim=True)
    direction = target / target_speed.clamp_min(1e-6)
    moving = ((target_speed - moving_threshold) / (full_speed - moving_threshold)).clamp(0., 1.)

    relative_xy = foot_velocity[..., :2] - root_velocity.unsqueeze(-2)
    foot_forward = (relative_xy * direction.unsqueeze(-2)).sum(-1)
    swing_progress = (foot_forward / target_speed.clamp_min(full_speed)).clamp(0., 1.)
    root_forward = (root_velocity * direction).sum(-1, keepdim=True)
    forward_progress = (root_forward / target_speed.clamp_min(full_speed)).clamp(0., 1.)
    # Allow a nonzero startup floor when initiating a step from rest (root_forward ~ 0)
    # so the policy can earn swing credit before pelvis velocity builds up, while
    # still gating out backward motion.
    not_reversing = ((root_forward + .05) / .05).clamp(0., 1.)
    progress_gate = not_reversing * (.35 + .65 * forward_progress)
    # Near-unloaded feet earn a lift/clearance signal before clearing the floor;
    # full swing reward combines clearance with directional foot advance.
    support = ((load - .10) / .25).clamp(0., 1.) * contact
    unload = (1. - load / .25).clamp(0., 1.)
    clear = ((clearance - .005) / (clearance_target - .005)).clamp(0., 1.)
    near_surface = ((clearance + .005) / .005).clamp(0., 1.)
    lift = (foot_velocity[..., 2] / .12).clamp(0., 1.) * near_surface * (1. - clear)
    step_quality = .60 * clear * swing_progress + .20 * clear + .20 * lift
    swing = support.flip(-1) * unload * step_quality
    swing = swing.sum(-1, keepdim=True)
    swing = swing * progress_gate * balance * moving

    # Normalize by a meaningful speed and cap the drift cost so rebounds
    # cannot dominate posture/velocity rewards. Heavily loaded feet count most.
    slip_cost = ((sole_speed / slip_scale).square().clamp_max(4.) * support).sum(-1, keepdim=True)
    flight = ~contact.any(-1, keepdim=True)
    return swing, -moving * slip_cost, -moving * flight, moving, support


class GaitReward:
    """One manager term so rewards and diagnostics share the same samples."""

    def __init__(self, cfg, env):
        self.task = env.command_manager.get_term("settle").task
        if cfg.params["full_speed_m_s"] <= self.task.moving_speed_threshold:
            raise ValueError("Gait full speed must exceed the SETTLE moving threshold")
        if cfg.params["clearance_target_m"] <= .005 or cfg.params["slip_scale_m_s"] <= 0.:
            raise ValueError("Gait requires clearance above 5 mm and a positive slip scale")
        self.feet = GaitFeet(env)
        self.sums = torch.zeros(8, device=env.device)

    def __call__(self, env, *, swing_weight, slip_weight, flight_weight, full_speed_m_s,
                 clearance_target_m, slip_scale_m_s):
        task = self.task
        target = task._reward_value("velocity", task.root_vel_ref_w)[:, :2]
        clearance, sole_speed, load, contact, foot_velocity = self.feet.sample()
        swing, slip, flight, moving, support = gait_terms(
            target, task.root_velocity_w()[:, :2], foot_velocity, clearance, sole_speed, load,
            contact, task._balance_factor(), task.moving_speed_threshold, full_speed_m_s,
            clearance_target_m, slip_scale_m_s,
        )
        active = (moving > 0).squeeze(-1)
        bearing = (support >= .5) & active.unsqueeze(-1)
        swinging = (~contact) & contact.flip(-1) & active.unsqueeze(-1)
        self.sums += torch.stack([
            active.sum(), bearing.sum(), (sole_speed * bearing).sum(),
            swinging.sum(), (clearance.clamp_min(0.) * swinging).sum(),
            ((contact.sum(-1) == 1) & active).sum(),
            ((~contact.any(-1)) & active).sum(), swing.sum(),
        ])
        return (swing_weight * swing + slip_weight * slip + flight_weight * flight).squeeze(-1)

    def tracking_diagnostics(self):
        s = self.sums
        names = ("moving_samples", "moving_loaded_slip_speed_m_s", "moving_swing_clearance_m",
                 "moving_single_support_fraction", "moving_flight_fraction", "swing_reward")
        moving = s[0].clamp_min(1)
        values = torch.stack([s[0], s[2] / s[1].clamp_min(1), s[4] / s[3].clamp_min(1),
                              s[5] / moving, s[6] / moving, s[7] / moving]).cpu().tolist()
        s.zero_()
        return {f"gait/{name}": val for name, val in zip(names, values)}
