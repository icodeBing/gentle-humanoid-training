"""Native mjlab managers with the source SETTLE load and reward semantics."""

from copy import deepcopy

import torch
import yaml
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from .compat import quat_apply_inverse
from .observations import auxiliary_targets, critic_error, get_task, oracle_velocity, proprioception
from .gait_reward import GaitReward, LowerBodyVariablePosture
from .robot import robot_cfg
from .task import SOURCE_CONFIG, SettleActionCfg, SettleCommandCfg


def standing_reward(env, name):
    value = getattr(get_task(env), name)()
    if isinstance(value, tuple):
        value, valid = value
        value = value * valid
    return value.flatten()


def regularization(env, name, min_width_m=0.18, torque_limit_nm=50.0, soft_ratio=0.35, threshold_bw=1.4):
    robot = env.scene["robot"]
    d, sensor = robot.data, env.scene["feet_ground_contact"]
    if name == "survival":
        return torch.ones(env.num_envs, device=env.device)
    if name == "feet_slip":
        ids = get_task(env).foot_asset_ids
        speed = d.body_link_lin_vel_w[:, ids, :2].square().sum(-1)
        return -(speed * (sensor.data.current_contact_time > 0)).sum(-1)
    if name == "impact_force_l2":
        first = sensor.compute_first_contact(env.step_dt)
        weight = env.sim.mj_model.body_mass.sum() * 9.81
        force = sensor.data.force_history.norm(dim=-1).mean(-1) / weight
        return -(force.square() * first).sum(-1).clamp_max(20)
    if name == "joint_vel_l2":
        previous = env.action_manager.get_term("joint_pos").last_substep_velocity
        return -((previous + d.joint_vel) * .5).square().sum(-1)
    if name == "action_rate_l2":
        return -mdp.action_rate_l2(env)
    if name == "joint_pos_limits":
        # Source normalizes soft-limit violations by (1 - soft_factor).
        return -mdp.joint_pos_limits(env) / .1
    if name == "torso_upright":
        # Official mjlab G1 upright reward on torso_link: exp(-xy_sq / 0.2).
        torso_id = get_task(env).torso_idx_asset
        torso_quat = d.body_link_quat_w[:, torso_id]
        gravity_w = torch.tensor((0., 0., -1.), device=env.device, dtype=torso_quat.dtype).expand(env.num_envs, 3)
        torso_gravity_b = quat_apply_inverse(torso_quat, gravity_w)
        return torch.exp(-torso_gravity_b[:, :2].square().sum(-1) / 0.2)
    if name == "torso_ang_vel":
        # Official mjlab G1 body_angular_velocity_penalty on torso_link roll/pitch.
        torso_id = get_task(env).torso_idx_asset
        return -d.body_link_ang_vel_w[:, torso_id, :2].square().sum(-1)
    if name == "heading_error":
        # In "fixed" mode: unsaturated quadratic lock to initial heading.
        # In "follow_pull" mode: Huber lock to latched hold_heading ONLY during rest/rear-backstep
        # so RC turns and pull-aligned forward/lateral turns are never fought.
        task = get_task(env)
        err = task._heading_error().squeeze(-1)
        if getattr(task, "heading_mode", "fixed") != "follow_pull":
            return -err.square()
        rc_act = task._reward_value("rc_active", task.rc_active)
        turn_align = task._reward_value("turn_align_mode", task.turn_align_mode)
        holding = (~rc_act) & (~turn_align)
        abs_e = err.abs()
        huber = torch.where(abs_e < 1.0, abs_e.square(), 2.0 * abs_e - 1.0).clamp_max(3.0)
        return -huber * holding.to(err.dtype)
    if name == "feet_min_distance":
        # Keep left/right feet separated laterally near hip width in pelvis frame.
        foot_ids = get_task(env).foot_asset_ids
        pos = d.body_link_pos_w[:, foot_ids]
        rel_b = quat_apply_inverse(d.root_link_quat_w, pos[:, 0] - pos[:, 1])
        deficit = (min_width_m - rel_b[:, 1]).clamp_min(0.)
        return -(deficit / 0.10).square().clamp_max(4.)
    if name == "self_collisions":
        self_sensor = env.scene["self_collision"]
        return -(self_sensor.data.found > 0).float().sum(dim=-1)
    if name == "ankle_torque":
        # Penalize ankle actuator effort (mild L2 + strong excess above soft_ratio * limit)
        # to eliminate 48 N·m foot-slap spikes while keeping gentle <18 N·m walking unconstrained.
        task = get_task(env)
        ankle_ids = getattr(task, "_ankle_joint_ids", None)
        if ankle_ids is None:
            ankle_ids, _ = robot.find_joints(".*ankle.*")
            task._ankle_joint_ids = ankle_ids
        ratio = d.qfrc_actuator[:, ankle_ids].abs() / torque_limit_nm
        excess = (ratio - soft_ratio).clamp_min(0.)
        return -(ratio.square() + 4.0 * excess.square()).sum(dim=-1).clamp_max(10.)
    if name == "feet_peak_force":
        # Penalize substep peak vertical ground reaction force above threshold_bw * BW
        # on every frame (not only first_contact) so landing slaps are cushioned.
        weight = env.sim.mj_model.body_mass.sum() * 9.81
        peak_bw = sensor.data.force_history[..., 2].abs().amax(dim=-1) / weight
        excess = (peak_bw - threshold_bw).clamp_min(0.)
        return -excess.square().sum(dim=-1).clamp_max(10.)
    raise KeyError(name)


def fall_over(env):
    gravity = env.scene["robot"].data.projected_gravity_b
    fallen = (gravity[:, :2].norm(dim=-1) >= .8) | (-gravity[:, 2] < .5)
    return fallen & (env.episode_length_buf > 5)


def settle_metric(env, name):
    c = get_task(env)
    velocity = c.asset.data.root_lin_vel_w[:, :2]
    target = c.root_vel_ref_w[:, :2]
    values = {
        "target_speed": target.norm(dim=-1),
        "actual_speed": velocity.norm(dim=-1),
        "velocity_error": (velocity - target).norm(dim=-1),
        "load": c.follow_input_force_w.norm(dim=-1),
        "excess": c.follow_excess_force_w.norm(dim=-1),
        "hand_error": (c.force_keypoint_w - c.asset.data.body_pos_w[:, c.force_apply_idx_asset]).norm(dim=-1).mean(-1),
    }
    return values[name]


def make_env_cfg(num_envs=1024, seed=0, student_train=False, curriculum_steps=500_000,
                 randomize=True, *, gait_enabled=True, student_variant="implicit", torso_replay=False):
    source = yaml.safe_load(SOURCE_CONFIG.read_text())
    feet = tuple(f"{s}_foot{i}_collision" for s in ("left", "right") for i in range(1, 8))
    events = {"reset_scene": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")}
    if randomize:
        events.update({
            "com": EventTermCfg(func=dr.body_com_offset, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("pelvis", "torso_link")),
                "operation": "add", "ranges": {i: (-.02, .02) for i in range(3)},
            }),
            "friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=feet),
                "operation": "abs", "ranges": (.3, 1.6), "shared_random": True,
            }),
            "gains": EventTermCfg(func=dr.pd_gains, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot"), "operation": "scale",
                "kp_range": (.9, 1.1), "kd_range": (.9, 1.1),
            }),
            "armature": EventTermCfg(func=dr.joint_armature, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "operation": "scale", "ranges": (.75, 1.25),
            }),
        })
    rewards = {name: RewardTermCfg(func=standing_reward, weight=params["weight"], params={"name": name})
               for name, params in source["reward"]["standing"].items()}
    rewards.update({name: RewardTermCfg(func=regularization, weight=params["weight"], params={"name": name})
                    for name, params in source["reward"]["loco"].items() if params.get("enabled", True)})
    if gait_enabled:
        # Replace legacy touchdown/lower-body terms with official mjlab G1 gait + posture.
        rewards.pop("yield_step_air_time")
        rewards.pop("stand_lower_body", None)
        rewards["gait"] = RewardTermCfg(func=GaitReward, weight=1., params=source["mjlab_gait"])
        for name, params in source.get("mjlab_posture", {}).items():
            if name == "lower_body_pose":
                rewards[name] = RewardTermCfg(
                    func=LowerBodyVariablePosture, weight=params["weight"],
                    params={"walking_threshold": params.get("walking_threshold", 0.05)},
                )
            else:
                extra = {k: v for k, v in params.items() if k != "weight"}
                rewards[name] = RewardTermCfg(func=regularization, weight=params["weight"], params={"name": name, **extra})
    cfg = ManagerBasedRlEnvCfg(
        seed=seed, decimation=4, episode_length_s=30., scale_rewards_by_dt=True,
        scene=SceneCfg(num_envs=num_envs, extent=3., entities={"robot": robot_cfg()},
            terrain=TerrainEntityCfg(terrain_type="plane"), sensors=(ContactSensorCfg(
                name="feet_ground_contact",
                primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"), reduce="netforce", num_slots=1,
                track_air_time=True, history_length=4,
            ), ContactSensorCfg(
                name="self_collision",
                primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                fields=("found",), reduce="none", num_slots=1,
            ))),
        sim=SimulationCfg(njmax=300, nconmax=150, contact_sensor_maxmatch=64,
                          mujoco=MujocoCfg(timestep=.005, iterations=10, ls_iterations=20)),
        commands={"settle": SettleCommandCfg(resampling_time_range=(1.e9, 1.e9),
            student_train=student_train, curriculum_steps=curriculum_steps)},
        actions={"joint_pos": SettleActionCfg(entity_name="robot", actuator_names=(".*",),
                                             joint_offset_range=(-.01, .01) if randomize else (0., 0.),
                                             scale=deepcopy(source["action"]["action_scaling"]))},
        observations={
            "policy": ObservationGroupCfg(terms={"proprio": ObservationTermCfg(func=proprioception)}),
            "priv": ObservationGroupCfg(terms={"privileged": ObservationTermCfg(func=proprioception, params={"privileged": True})}),
            "priv_critic": ObservationGroupCfg(terms={"error": ObservationTermCfg(func=critic_error)}),
        },
        events=events, rewards=rewards,
        metrics={name: MetricsTermCfg(func=settle_metric, params={"name": name})
                 for name in ("target_speed", "actual_speed", "velocity_error", "load", "excess", "hand_error")},
        terminations={"fall_over": TerminationTermCfg(func=fall_over),
                      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        viewer=ViewerConfig(entity_name="robot", body_name="torso_link", distance=3.2,
                            elevation=-15., azimuth=45.),
    )
    if student_variant == "aux":
        cfg.observations["aux_target"] = ObservationGroupCfg(
            terms={"targets": ObservationTermCfg(func=auxiliary_targets)})
    elif student_variant == "oracle":
        cfg.observations["oracle_velocity"] = ObservationGroupCfg(
            terms={"velocity": ObservationTermCfg(func=oracle_velocity)})
    if torso_replay:
        cfg.commands["settle"].torso_replay = True
    return cfg
