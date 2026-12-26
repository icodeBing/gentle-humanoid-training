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

from .compat import quat_apply, quat_apply_inverse
from .observations import auxiliary_targets, critic_error, get_task, oracle_velocity, proprioception
from .gait_reward import GaitReward, LowerBodyVariablePosture
from .robot import robot_cfg
from .task import SOURCE_CONFIG, SettleActionCfg, SettleCommandCfg, task_config_path


def standing_reward(env, name):
    value = getattr(get_task(env), name)()
    if isinstance(value, tuple):
        value, valid = value
        value = value * valid
    return value.flatten()


def regularization(env, name, min_width_m=0.18, torque_limit_nm=50.0, soft_ratio=0.35, threshold_bw=1.4,
                   toe_in_mult=2.0, max_err_rad=0.5, std=0.25, pos_scale=1.2, quad_scale=2.0,
                   yaw_weight=0.8, wrist_weight=1.2, comfort_limit_rad=0.55, comfort_weight=1.5,
                   wrist_mult=2.0, wrist_limit_nm=5.0, shoulder_limit_nm=25.0):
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
    if name == "arm_torque":
        # Lightweight G1 arm anti-saturation penalty (wrist 5 N·m, shoulder/elbow 25 N·m):
        # mild quadratic effort + strong penalty above soft_ratio of actuator torque limit.
        task = get_task(env)
        cache = getattr(task, "_arm_torque_cache", None)
        if cache is None:
            arm_j, arm_names = robot.find_joints(r".*(shoulder|elbow|wrist).*")
            limits = [wrist_limit_nm if "wrist" in jn else shoulder_limit_nm for jn in arm_names]
            cache = (
                torch.tensor(arm_j, device=env.device, dtype=torch.long),
                torch.tensor(limits, device=env.device, dtype=d.qfrc_actuator.dtype),
            )
            task._arm_torque_cache = cache
        arm_j, limits = cache
        ratio = d.qfrc_actuator[:, arm_j].abs() / limits
        excess = (ratio - soft_ratio).clamp_min(0.)
        return -(0.15 * ratio.square() + 4.0 * excess.square()).mean(dim=-1).clamp_max(10.)
    if name == "feet_peak_force":
        # Penalize substep peak vertical ground reaction force above threshold_bw * BW
        # on every frame (not only first_contact) so landing slaps are cushioned.
        weight = env.sim.mj_model.body_mass.sum() * 9.81
        peak_bw = sensor.data.force_history[..., 2].abs().amax(dim=-1) / weight
        excess = (peak_bw - threshold_bw).clamp_min(0.)
        return -excess.square().sum(dim=-1).clamp_max(10.)
    if name == "feet_yaw_alignment":
        # Align both feet parallel to the pelvis forward axis to eliminate pigeon-toeing
        # (especially asymmetric toe-in). Relax gently during active yaw turns.
        task = get_task(env)
        foot_ids = task.foot_asset_ids
        foot_quat = d.body_link_quat_w[:, foot_ids]
        fwd_local = torch.tensor((1., 0., 0.), device=env.device, dtype=foot_quat.dtype).expand_as(foot_quat[..., :3])
        foot_fwd_w = quat_apply(foot_quat, fwd_local)
        root_q = d.root_link_quat_w[:, None, :].expand_as(foot_quat)
        foot_fwd_b = quat_apply_inverse(root_q, foot_fwd_w)
        foot_yaw = torch.atan2(foot_fwd_b[..., 1], foot_fwd_b[..., 0])
        # Left foot (0): negative yaw = toe-in; right foot (1): positive yaw = toe-in.
        toe_in = torch.stack((-foot_yaw[:, 0], foot_yaw[:, 1]), dim=-1).clamp_min(0.)
        err_sq = foot_yaw.clamp(-max_err_rad, max_err_rad).square()
        toe_in_sq = toe_in.clamp_max(max_err_rad).square()
        cost = (err_sq + toe_in_mult * toe_in_sq).sum(dim=-1)
        if getattr(task, "heading_mode", "fixed") == "follow_pull":
            target_wz = task._reward_value("target_yaw_rate", task.target_yaw_rate).abs()
            gate = torch.where(target_wz > 0.15, 0.35, 1.0)
            cost = cost * gate
        return -cost
    if name == "idle_arm_posture":
        # Side-gated default posture for unloaded/recovered arms (adapted from AMP-mjlab-pt2
        # & yidong_rl_mjlab). Loaded or still-recovering sides receive strictly zero pull.
        task = get_task(env)
        cache = getattr(task, "_idle_arm_cache", None)
        if cache is None:
            left_j, _ = robot.find_joints(r"^left_(shoulder|elbow|wrist).*")
            right_j, _ = robot.find_joints(r"^right_(shoulder|elbow|wrist).*")
            force_names = [robot.body_names[int(i)] for i in task.force_apply_idx_asset]
            left_f = [k for k, bn in enumerate(force_names) if "left" in bn]
            right_f = [k for k, bn in enumerate(force_names) if "right" in bn]
            cache = (
                torch.tensor(left_j, device=env.device, dtype=torch.long),
                torch.tensor(right_j, device=env.device, dtype=torch.long),
                left_f, right_f,
            )
            task._idle_arm_cache = cache
        left_j, right_j, left_f, right_f = cache
        q_ref = task.target_joint_pos_obs() if hasattr(task, "target_joint_pos_obs") else d.default_joint_pos
        q_err = d.joint_pos - q_ref
        left_err = q_err[:, left_j].square().mean(dim=-1)
        right_err = q_err[:, right_j].square().mean(dim=-1)
        offset = (task.force_keypoint_b - task.nominal_hand_b).norm(dim=-1)
        enabled = task._reward_value("enabled", task.force_enable) if hasattr(task, "_reward_value") else task.force_enable
        active = enabled.squeeze(-1) | (offset > 0.005)
        left_loaded = active[:, left_f].any(dim=-1) if left_f else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        right_loaded = active[:, right_f].any(dim=-1) if right_f else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        inv_var = 1.0 / (std * std)
        left_score = pos_scale * torch.exp(-left_err * inv_var) - quad_scale * left_err.clamp_max(1.0)
        right_score = pos_scale * torch.exp(-right_err * inv_var) - quad_scale * right_err.clamp_max(1.0)
        return 0.5 * ((~left_loaded).to(q_err.dtype) * left_score + (~right_loaded).to(q_err.dtype) * right_score)
    if name == "arm_nullspace":
        # Regularize G1 arm nullspace DOFs unconstrained by 3D wrist position tracking:
        # coaxial shoulder_yaw + all 6 wrist RPY joints + shoulder pitch/roll comfort cone.
        task = get_task(env)
        cache = getattr(task, "_arm_nullspace_cache", None)
        if cache is None:
            yaw_j, _ = robot.find_joints(r".*_shoulder_yaw_joint$")
            wrist_j, _ = robot.find_joints(r".*_wrist_(roll|pitch|yaw)_joint$")
            pr_j, _ = robot.find_joints(r".*_shoulder_(pitch|roll)_joint$")
            cache = (
                torch.tensor(yaw_j, device=env.device, dtype=torch.long),
                torch.tensor(wrist_j, device=env.device, dtype=torch.long),
                torch.tensor(pr_j, device=env.device, dtype=torch.long),
            )
            task._arm_nullspace_cache = cache
        yaw_j, wrist_j, pr_j = cache
        q_ref = task.target_joint_pos_obs() if hasattr(task, "target_joint_pos_obs") else d.default_joint_pos
        q_err = d.joint_pos - q_ref
        yaw_cost = yaw_weight * q_err[:, yaw_j].square().clamp_max(4.0).mean(dim=-1)
        wrist_cost = wrist_weight * q_err[:, wrist_j].square().clamp_max(4.0).mean(dim=-1)
        pr_excess = (q_err[:, pr_j].abs() - comfort_limit_rad).clamp_min(0.)
        comfort_cost = comfort_weight * pr_excess.square().clamp_max(2.0).mean(dim=-1)
        return -(yaw_cost + wrist_cost + comfort_cost)
    if name == "arm_joint_vel_l2":
        # Dedicated arm & wrist velocity damping to suppress high-frequency jitter
        # without impeding slow compliant yielding.
        task = get_task(env)
        cache = getattr(task, "_arm_vel_cache", None)
        if cache is None:
            arm_j, arm_names = robot.find_joints(r".*(shoulder|elbow|wrist).*")
            weights = [wrist_mult if "wrist" in jn else 1.0 for jn in arm_names]
            cache = (
                torch.tensor(arm_j, device=env.device, dtype=torch.long),
                torch.tensor(weights, device=env.device, dtype=d.joint_vel.dtype),
            )
            task._arm_vel_cache = cache
        arm_j, weights = cache
        previous = env.action_manager.get_term("joint_pos").last_substep_velocity
        v_arm = 0.5 * (previous[:, arm_j] + d.joint_vel[:, arm_j])
        return -(v_arm.square() * weights).sum(dim=-1).clamp_max(25.0)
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
                 randomize=True, *, gait_enabled=True, student_variant="implicit", torso_replay=False,
                 task_name="settle"):
    source = yaml.safe_load(task_config_path(task_name).read_text())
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
                lb_params = {"walking_threshold": params.get("walking_threshold", 0.05)}
                if "squat_relax_std" in params:
                    lb_params["squat_relax_std"] = params["squat_relax_std"]
                if "squat_relax_drop_m" in params:
                    lb_params["squat_relax_drop_m"] = params["squat_relax_drop_m"]
                rewards[name] = RewardTermCfg(
                    func=LowerBodyVariablePosture, weight=params["weight"],
                    params=lb_params,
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
            task_name=task_name, student_train=student_train, curriculum_steps=curriculum_steps)},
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
