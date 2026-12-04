import torch
import hydra
import numpy as np
import einops
import itertools
import os
import datetime
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

from torchrl.envs.utils import set_exploration_type, ExplorationType
from tensordict.nn import TensorDictSequential

from active_adaptation.learning import ALGOS
from active_adaptation.utils.export import DeploymentPolicy, export_onnx
from scripts.utils.helpers import EpisodeStats, make_env_policy, ObsNorm

def play(cfg):
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    
    app_launcher = AppLauncher(OmegaConf.to_container(cfg.app))
    simulation_app = app_launcher.app

    env, policy, vecnorm, _ = make_env_policy(cfg)

    if cfg.export_policy:
        import time
        import copy
        FILE_PATH = os.path.dirname(__file__)
        try:
            _policy = DeploymentPolicy(policy, vecnorm)
            reference_policy = copy.deepcopy(policy.get_rollout_policy("eval")).cpu().eval()
            obs_norm = ObsNorm.from_vecnorm(vecnorm, reference_policy.in_keys).cpu()
            reference_policy = TensorDictSequential(obs_norm, reference_policy).eval()
            generator = torch.Generator().manual_seed(0)
            with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
                for _ in range(3):
                    # ObsNorm modifies TensorDict values in place; each check
                    # must start from fresh raw, unnormalized observations.
                    raw = env.observation_spec[0].zero().cpu().unsqueeze(0)
                    for key in _policy.input_names:
                        raw[key] = (torch.randn(raw[key].shape, generator=generator)
                                    * getattr(_policy, f"{key}_scale")
                                    + getattr(_policy, f"{key}_loc"))
                    inputs = tuple(raw[key].clone() for key in _policy.input_names)
                    torch.testing.assert_close(
                        _policy(*inputs), reference_policy(raw.clone())["action"], rtol=1e-5, atol=1e-6,
                    )
                print("[Export] Original rollout / deterministic deployment parity passed (3 cases)")
                start = time.perf_counter()
                for _ in range(100):
                    _policy(*inputs)
                print(f"Inference time of policy: {(time.perf_counter() - start) / 100}")

            time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
            path = os.path.join(FILE_PATH, "..", "exports", f"{cfg.task.name}-{time_str}", "policy.onnx")
            base_env = env.base_env
            asset = base_env.scene["robot"]
            action_manager = base_env.action_manager
            meta = dict(
                action_scaling=dict(cfg.task.action.get("action_scaling")),
                joint_names=list(asset.joint_names),
                action_joint_names=list(action_manager.joint_names),
                default_joint_pos=asset.data.default_joint_pos[0].cpu().tolist(),
                resolved_action_scaling=action_manager.action_scaling.cpu().tolist(),
                observation_terms=OmegaConf.to_container(cfg.task.observation.policy, resolve=True),
                control_dt=float(cfg.task.sim.step_dt),
                isaac_physics_dt=float(cfg.task.sim.isaac_physics_dt),
                source_checkpoint=os.path.abspath(cfg.checkpoint_path),
                root_velocity_point="link" if cfg.task.get("command", {}).get("link_velocity_tracking", False) else "com",
            )
            export_onnx(_policy, inputs, path, meta)
        except Exception:
            try:
                env.close()
            finally:
                simulation_app.close()
            raise

        if cfg.get("export_only", False):
            print(f"[Export] Completed: {os.path.dirname(os.path.abspath(path))}")
            try:
                env.close()
            finally:
                simulation_app.close()
            return

    stats_keys = [
        k for k in env.reward_spec.keys(True, True) 
        if isinstance(k, tuple) and k[0]=="stats"
    ]
    episode_stats = EpisodeStats(stats_keys, device=env.device)
    policy = policy.get_rollout_policy("eval")

    td_ = env.reset()
    
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        for i in itertools.count():
            td_ = policy(td_)
            td, td_ = env.step_and_maybe_reset(td_)
            episode_stats.add(td)

            if len(episode_stats) >= env.num_envs:
                print("Step", i)
                for k, v in sorted(episode_stats.pop().items(True, True)):
                    print(k, torch.mean(v).item())
    
    env.close()
    simulation_app.close()
