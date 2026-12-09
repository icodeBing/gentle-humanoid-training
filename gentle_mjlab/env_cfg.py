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
from .observations import critic_error, get_task, proprioception
from .gait_reward import GaitReward
from .robot import robot_cfg
from .task import SOURCE_CONFIG, SettleActionCfg, SettleCommandCfg


def standing_reward(env, name):
    value = getattr(get_task(env), name)()
    if isinstance(value, tuple):
        value, valid = value
        value = value * valid
    return value.flatten()


def regularization(env, name):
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
        torso_id = get_task(env).torso_idx_asset
        torso_quat = d.body_link_quat_w[:, torso_id]
        gravity_w = torch.tensor((0., 0., -1.), device=env.device, dtype=torso_quat.dtype).expand(env.num_envs, 3)
        torso_gravity_b = quat_apply_inverse(torso_quat, gravity_w)
        return -torso_gravity_b[:, :2].square().sum(-1).clamp_max(1.)
    if name == "waist_posture":
        waist_ids = getattr(env, "_settle_waist_ids", None)
        if waist_ids is None:
            waist_ids = torch.tensor(
                [i for i, jname in enumerate(robot.joint_names) if "waist" in jname],
                device=env.device, dtype=torch.long,
            )
            env._settle_waist_ids = waist_ids
        if waist_ids.numel() == 0:
            return torch.zeros(env.num_envs, device=env.device)
        return -(d.joint_pos[:, waist_ids] - d.default_joint_pos[:, waist_ids]).square().sum(-1)
    if name == "leg_alignment":
        cache = getattr(env, "_settle_leg_align", None)
        if cache is None:
            ids, weights = [], []
            for i, jname in enumerate(robot.joint_names):
                if "hip_yaw" in jname or "ankle_roll" in jname:
                    ids.append(i)
                    weights.append(1.0)
                elif "hip_roll" in jname:
                    ids.append(i)
                    weights.append(0.5)
            cache = (
                torch.tensor(ids, device=env.device, dtype=torch.long),
                torch.tensor(weights, device=env.device, dtype=d.joint_pos.dtype),
            )
            env._settle_leg_align = cache
        ids, weights = cache
        if ids.numel() == 0:
            return torch.zeros(env.num_envs, device=env.device)
        diff = d.joint_pos[:, ids] - d.default_joint_pos[:, ids]
        return -(diff.square() * weights).sum(-1)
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
                 randomize=True, *, gait_enabled=True):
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
        # Replace the sparse touchdown bonus with dense swing and support feedback.
        rewards.pop("yield_step_air_time")
        rewards["gait"] = RewardTermCfg(func=GaitReward, weight=1., params=source["mjlab_gait"])
        for name, params in source.get("mjlab_posture", {}).items():
            rewards[name] = RewardTermCfg(func=regularization, weight=params["weight"], params={"name": name})
    cfg = ManagerBasedRlEnvCfg(
        seed=seed, decimation=4, episode_length_s=30., scale_rewards_by_dt=True,
        scene=SceneCfg(num_envs=num_envs, extent=3., entities={"robot": robot_cfg()},
            terrain=TerrainEntityCfg(terrain_type="plane"), sensors=(ContactSensorCfg(
                name="feet_ground_contact",
                primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"), reduce="netforce", num_slots=1,
                track_air_time=True, history_length=4,
            ),)),
        sim=SimulationCfg(njmax=300, nconmax=100, contact_sensor_maxmatch=64,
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
    return cfg
